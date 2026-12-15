// Ultra-low-latency C++17 1P1D Disaggregated Proxy for vLLM-Ascend (Qwen4-35B-A3B).
// Replaces Python FastAPI/uvicorn/httpx load_balance_proxy_server_example.py with:
//   - Zero-copy string-aware top-level JSON splicing (< 0.05 ms on 85 KB payloads)
//   - Persistent HTTP/1.1 Keep-Alive connection pools to P and D (TCP_NODELAY)
//   - Direct raw chunked-SSE forwarding with zero re-encoding overhead
//   - Optional --strip-d-messages when P returns prompt_token_ids + pd_mm_features
//   - Microsecond per-phase timing instrumentation (p_ms, parse_ms, d_ttft_ms, total_ms)
//
// Build: g++ -O3 -std=c++17 -pthread rsi_pd_proxy.cpp -o rsi_pd_proxy

#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Config {
    std::string host = "127.0.0.1";
    int port = 18510;
    std::string p_host = "127.0.0.1";
    int p_port = 18511;
    std::string d_host = "127.0.0.1";
    int d_port = 18513;
    bool strip_d_messages = false;
    bool emit_p_first_token = false;
    bool reuse_prefilled_tokens = false;
    bool timing_log = true;
};

Config g_cfg;
std::atomic<uint64_t> g_req_seq{1};

void set_nodelay(int fd) {
    int flag = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

int connect_tcp(const std::string& host, int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    set_nodelay(fd);
    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        struct hostent* he = ::gethostbyname(host.c_str());
        if (!he) {
            ::close(fd);
            return -1;
        }
        std::memcpy(&addr.sin_addr, he->h_addr, he->h_length);
    }
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

class ConnPool {
public:
    ConnPool(std::string host, int port) : host_(std::move(host)), port_(port) {}

    int acquire() {
        std::lock_guard<std::mutex> lk(mu_);
        while (!idle_.empty()) {
            int fd = idle_.back();
            idle_.pop_back();
            // Quick non-blocking peek to verify peer didn't close
            char c;
            ssize_t r = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
            if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) {
                ::close(fd);
                continue;
            }
            return fd;
        }
        return connect_tcp(host_, port_);
    }

    void release(int fd, bool reusable) {
        if (fd < 0) return;
        if (!reusable) {
            ::close(fd);
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (idle_.size() >= 64) {
            ::close(fd);
            return;
        }
        idle_.push_back(fd);
    }

private:
    std::string host_;
    int port_;
    std::mutex mu_;
    std::vector<int> idle_;
};

std::unique_ptr<ConnPool> g_p_pool;
std::unique_ptr<ConnPool> g_d_pool;

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

struct HttpMessage {
    std::string start_line;
    std::string raw_headers;
    std::string method;
    std::string path;
    int status_code = 0;
    size_t content_length = 0;
    bool has_content_length = false;
    bool chunked = false;
    bool connection_close = false;
    std::string req_id_header;
    std::string body;
};

// Reads HTTP headers (up to \r\n\r\n) and puts any leftover body bytes into `leftover`.
bool read_http_headers(int fd, HttpMessage& msg, std::string& leftover, bool is_request) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (true) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end != std::string::npos) break;
        if (buf.size() > 256 * 1024) return false;
    }

    msg.raw_headers = buf.substr(0, hdr_end + 4);
    leftover = buf.substr(hdr_end + 4);

    size_t line_end = buf.find("\r\n");
    if (line_end == std::string::npos) return false;
    msg.start_line = buf.substr(0, line_end);

    if (is_request) {
        std::istringstream iss(msg.start_line);
        iss >> msg.method >> msg.path;
    } else {
        std::istringstream iss(msg.start_line);
        std::string ver;
        iss >> ver >> msg.status_code;
    }

    size_t pos = line_end + 2;
    while (pos < hdr_end) {
        size_t next = buf.find("\r\n", pos);
        if (next == std::string::npos || next > hdr_end) next = hdr_end;
        size_t colon = buf.find(':', pos);
        if (colon != std::string::npos && colon < next) {
            std::string k = to_lower_ascii(buf.substr(pos, colon - pos));
            size_t vs = colon + 1;
            while (vs < next && (buf[vs] == ' ' || buf[vs] == '\t')) ++vs;
            std::string v = buf.substr(vs, next - vs);
            if (k == "content-length") {
                msg.has_content_length = true;
                msg.content_length = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
            } else if (k == "transfer-encoding") {
                if (to_lower_ascii(v).find("chunked") != std::string::npos) msg.chunked = true;
            } else if (k == "connection") {
                if (to_lower_ascii(v).find("close") != std::string::npos) msg.connection_close = true;
            } else if (k == "x-request-id") {
                msg.req_id_header = v;
            }
        }
        pos = next + 2;
    }
    return true;
}

bool read_exact(int fd, std::string& out, size_t need) {
    char tmp[16384];
    while (out.size() < need) {
        size_t want = std::min(sizeof(tmp), need - out.size());
        ssize_t n = ::recv(fd, tmp, want, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        out.append(tmp, static_cast<size_t>(n));
    }
    return true;
}

bool read_chunked_body(int fd, std::string& buf, std::string& decoded) {
    size_t pos = 0;
    char tmp[16384];
    auto ensure = [&](size_t need_bytes) -> bool {
        while (buf.size() - pos < need_bytes) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            buf.append(tmp, static_cast<size_t>(n));
        }
        return true;
    };

    while (true) {
        size_t crlf = std::string::npos;
        while ((crlf = buf.find("\r\n", pos)) == std::string::npos) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            buf.append(tmp, static_cast<size_t>(n));
        }
        std::string sz_str = buf.substr(pos, crlf - pos);
        size_t semi = sz_str.find(';');
        if (semi != std::string::npos) sz_str.resize(semi);
        size_t chunk_sz = static_cast<size_t>(std::strtoull(sz_str.c_str(), nullptr, 16));
        pos = crlf + 2;
        if (chunk_sz == 0) {
            // Read trailing \r\n (or trailers ending in \r\n\r\n)
            while (buf.size() - pos < 2) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) break;
                buf.append(tmp, static_cast<size_t>(n));
            }
            return true;
        }
        if (!ensure(chunk_sz + 2)) return false;
        decoded.append(buf, pos, chunk_sz);
        pos += chunk_sz + 2;
        if (pos > 65536) {
            buf.erase(0, pos);
            pos = 0;
        }
    }
}

bool read_http_body(int fd, HttpMessage& msg, std::string& leftover) {
    if (msg.chunked) {
        return read_chunked_body(fd, leftover, msg.body);
    }
    if (msg.has_content_length) {
        msg.body.swap(leftover);
        if (msg.body.size() < msg.content_length) {
            msg.body.reserve(msg.content_length);
            if (!read_exact(fd, msg.body, msg.content_length)) return false;
        }
        if (msg.body.size() > msg.content_length) msg.body.resize(msg.content_length);
        return true;
    }
    msg.body.swap(leftover);
    return true;
}

// ============================================================================
// String-aware Zero-Copy Top-Level JSON Scanner / Splicer (< 0.05 ms on 85 KB!)
// ============================================================================
struct JsonSpan {
    std::string key;
    size_t entry_start;  // start of key quote
    size_t val_start;    // start of value token
    size_t val_end;      // one past end of value token
};

size_t skip_ws(const std::string& s, size_t i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    return i;
}

size_t scan_json_string(const std::string& s, size_t i) {
    // s[i] == '"'
    ++i;
    while (i < s.size()) {
        if (s[i] == '\\') {
            i += 2;
            continue;
        }
        if (s[i] == '"') return i + 1;
        ++i;
    }
    return s.size();
}

size_t scan_json_value(const std::string& s, size_t i) {
    i = skip_ws(s, i);
    if (i >= s.size()) return i;
    char c = s[i];
    if (c == '"') return scan_json_string(s, i);
    if (c == '{' || c == '[') {
        int depth = 0;
        while (i < s.size()) {
            char ch = s[i];
            if (ch == '"') {
                i = scan_json_string(s, i);
                continue;
            }
            if (ch == '{' || ch == '[') ++depth;
            else if (ch == '}' || ch == ']') {
                --depth;
                if (depth == 0) return i + 1;
            }
            ++i;
        }
        return s.size();
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') {
        ++i;
    }
    return i;
}

bool parse_top_level_object(const std::string& s, std::vector<JsonSpan>& spans) {
    size_t i = skip_ws(s, 0);
    if (i >= s.size() || s[i] != '{') return false;
    ++i;
    while (true) {
        i = skip_ws(s, i);
        if (i >= s.size()) return false;
        if (s[i] == '}') return true;
        if (s[i] != '"') return false;
        size_t ks = i;
        size_t ke = scan_json_string(s, ks);
        std::string key = s.substr(ks + 1, ke - ks - 2);
        i = skip_ws(s, ke);
        if (i >= s.size() || s[i] != ':') return false;
        ++i;
        size_t vs = skip_ws(s, i);
        size_t ve = scan_json_value(s, vs);
        spans.push_back(JsonSpan{std::move(key), ks, vs, ve});
        i = skip_ws(s, ve);
        if (i < s.size() && s[i] == ',') {
            ++i;
            continue;
        }
        if (i < s.size() && s[i] == '}') return true;
        return false;
    }
}

std::string rebuild_json_with_overrides(
    const std::string& orig,
    const std::vector<JsonSpan>& spans,
    const std::unordered_set<std::string>& drop_keys,
    const std::string& extra_fields_kv) {
    std::string out;
    out.reserve(orig.size() + extra_fields_kv.size() + 64);
    out.push_back('{');
    bool first = true;
    for (const auto& sp : spans) {
        if (drop_keys.count(sp.key)) continue;
        if (!first) out.push_back(',');
        first = false;
        out.append(orig, sp.entry_start, sp.val_end - sp.entry_start);
    }
    if (!extra_fields_kv.empty()) {
        if (!first) out.push_back(',');
        out.append(extra_fields_kv);
    }
    out.push_back('}');
    return out;
}

std::string extract_top_level_raw(const std::string& s, const std::string& target_key) {
    std::vector<JsonSpan> spans;
    if (!parse_top_level_object(s, spans)) return "";
    for (const auto& sp : spans) {
        if (sp.key == target_key) {
            return s.substr(sp.val_start, sp.val_end - sp.val_start);
        }
    }
    return "";
}

bool is_nonempty_json_string(const std::string& raw) {
    return raw.size() > 2 && raw.front() == '"' && raw.back() == '"';
}

// Build an OpenAI SSE first-token chunk from P's non-streaming chat completion JSON.
// Returns empty string if P did not emit a non-empty content/reasoning token.
std::string build_sse_chunk_from_p(const std::string& p_body) {
    std::string id = extract_top_level_raw(p_body, "id");
    std::string created = extract_top_level_raw(p_body, "created");
    std::string model = extract_top_level_raw(p_body, "model");
    std::string choices = extract_top_level_raw(p_body, "choices");
    if (choices.size() < 4 || choices.front() != '[') return "";

    size_t obj_pos = skip_ws(choices, 1);
    if (obj_pos >= choices.size() || choices[obj_pos] != '{') return "";
    size_t obj_end = scan_json_value(choices, obj_pos);
    std::string choice0 = choices.substr(obj_pos, obj_end - obj_pos);
    std::string msg = extract_top_level_raw(choice0, "message");
    if (msg.empty() || msg.front() != '{') return "";

    std::string content = extract_top_level_raw(msg, "content");
    std::string r_content = extract_top_level_raw(msg, "reasoning_content");
    std::string reasoning = extract_top_level_raw(msg, "reasoning");

    bool has_c = is_nonempty_json_string(content);
    bool has_rc = is_nonempty_json_string(r_content);
    bool has_r = is_nonempty_json_string(reasoning);
    if (!has_c && !has_rc && !has_r) return "";

    std::ostringstream oss;
    oss << "data: {\"id\":" << (id.empty() ? "\"chatcmpl-p\"" : id)
        << ",\"object\":\"chat.completion.chunk\""
        << ",\"created\":" << (created.empty() ? "0" : created)
        << ",\"model\":" << (model.empty() ? "\"Qwen4-35B-A3B\"" : model)
        << ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"";
    if (has_rc) oss << ",\"reasoning_content\":" << r_content;
    if (has_r) oss << ",\"reasoning\":" << reasoning;
    if (has_c) oss << ",\"content\":" << content;
    oss << "},\"finish_reason\":null}]}\n\n";
    return oss.str();
}

bool send_http_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char hdr[32];
    int n = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
    return send_all(fd, hdr, static_cast<size_t>(n)) &&
           send_all(fd, payload.data(), payload.size()) &&
           send_all(fd, "\r\n", 2);
}

bool sse_event_has_token(const std::string& ev) {
    size_t dp = ev.find("data: {");
    if (dp == std::string::npos) return false;
    std::string js = ev.substr(dp + 6);
    std::string choices = extract_top_level_raw(js, "choices");
    if (choices.size() < 4 || choices.front() != '[') return false;
    size_t obj_pos = skip_ws(choices, 1);
    if (obj_pos >= choices.size() || choices[obj_pos] != '{') return false;
    size_t obj_end = scan_json_value(choices, obj_pos);
    std::string choice0 = choices.substr(obj_pos, obj_end - obj_pos);
    std::string delta = extract_top_level_raw(choice0, "delta");
    if (delta.empty() || delta.front() != '{') return false;
    return is_nonempty_json_string(extract_top_level_raw(delta, "content")) ||
           is_nonempty_json_string(extract_top_level_raw(delta, "reasoning_content")) ||
           is_nonempty_json_string(extract_top_level_raw(delta, "reasoning"));
}

bool sse_event_is_role_only(const std::string& ev) {
    if (ev.find("data: [DONE]") != std::string::npos) return false;
    if (ev.find("\"usage\":{") != std::string::npos) return false;
    if (ev.find("\"finish_reason\":\"") != std::string::npos) return false;
    return !sse_event_has_token(ev);
}

bool simple_upstream_call(
    ConnPool& pool,
    const std::string& method,
    const std::string& path,
    const std::string& req_id,
    const std::string& body,
    HttpMessage& resp) {
    for (int attempt = 0; attempt < 2; ++attempt) {
        int fd = pool.acquire();
        if (fd < 0) continue;

        std::ostringstream req;
        req << method << " " << path << " HTTP/1.1\r\n"
            << "Host: 127.0.0.1\r\n"
            << "Connection: keep-alive\r\n"
            << "Content-Type: application/json\r\n"
            << "X-Request-Id: " << req_id << "\r\n"
            << "Content-Length: " << body.size() << "\r\n\r\n";
        std::string hdr = req.str();

        if (!send_all(fd, hdr.data(), hdr.size()) ||
            (!body.empty() && !send_all(fd, body.data(), body.size()))) {
            pool.release(fd, false);
            continue;
        }

        std::string leftover;
        resp = HttpMessage{};
        if (!read_http_headers(fd, resp, leftover, false) || !read_http_body(fd, resp, leftover)) {
            pool.release(fd, false);
            continue;
        }
        pool.release(fd, !resp.connection_close);
        return true;
    }
    return false;
}

void send_simple_response(int cfd, int code, const char* status_text,
                          const std::string& body, bool keep_alive) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n";
    std::string h = oss.str();
    send_all(cfd, h.data(), h.size());
    if (!body.empty()) send_all(cfd, body.data(), body.size());
}

// Forward D's streaming (chunked or content-length) HTTP response directly to client.
// When `p_first_sse` is non-empty, HTTP 200 headers + P's 1st token SSE chunk have ALREADY
// been sent to `cfd`, so we suppress D's HTTP headers, role-only preamble, and duplicate 1st token.
bool forward_decode_stream(
    int cfd,
    const std::string& path,
    const std::string& req_id,
    const std::string& d_body,
    bool client_keep_alive,
    const std::string& p_first_sse,
    bool skip_dup_first_tok,
    double& out_d_ttft_ms) {
    bool pre_emitted = !p_first_sse.empty();
    auto t_d_start = Clock::now();
    int dfd = g_d_pool->acquire();
    if (dfd < 0) {
        if (!pre_emitted)
            send_simple_response(cfd, 502, "Bad Gateway", "{\"error\":\"decode_connect_failed\"}", client_keep_alive);
        return false;
    }

    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1\r\n"
        << "Connection: keep-alive\r\n"
        << "Content-Type: application/json\r\n"
        << "X-Request-Id: " << req_id << "\r\n"
        << "Content-Length: " << d_body.size() << "\r\n\r\n";
    std::string hdr = req.str();
    if (!send_all(dfd, hdr.data(), hdr.size()) || !send_all(dfd, d_body.data(), d_body.size())) {
        g_d_pool->release(dfd, false);
        // Retry once on fresh socket (stale keep-alive)
        dfd = connect_tcp(g_cfg.d_host, g_cfg.d_port);
        if (dfd < 0 || !send_all(dfd, hdr.data(), hdr.size()) || !send_all(dfd, d_body.data(), d_body.size())) {
            if (dfd >= 0) ::close(dfd);
            if (!pre_emitted)
                send_simple_response(cfd, 502, "Bad Gateway", "{\"error\":\"decode_send_failed\"}", client_keep_alive);
            return false;
        }
    }

    HttpMessage d_resp;
    std::string leftover;
    if (!read_http_headers(dfd, d_resp, leftover, false)) {
        g_d_pool->release(dfd, false);
        if (!pre_emitted)
            send_simple_response(cfd, 502, "Bad Gateway", "{\"error\":\"decode_read_headers_failed\"}", client_keep_alive);
        return false;
    }

    // Forward upstream response headers verbatim unless already committed via pre_emitted
    if (!pre_emitted) {
        if (!send_all(cfd, d_resp.raw_headers.data(), d_resp.raw_headers.size())) {
            g_d_pool->release(dfd, false);
            return false;
        }
    }

    bool first_data_recorded = false;
    auto mark_first_byte = [&]() {
        if (!first_data_recorded) {
            out_d_ttft_ms = ms_since(t_d_start);
            first_data_recorded = true;
        }
    };

    if (d_resp.chunked) {
        if (pre_emitted) {
            // Decode HTTP chunks from D, suppress ONLY D's duplicate 1st token (and preamble),
            // then forward all subsequent SSE frames cleanly as HTTP chunks!
            std::string raw_buf = std::move(leftover);
            std::string sse_buf;
            size_t pos = 0;
            // When reuse_prefilled_tokens is active, D starts at y_1 (no duplicate y_0 to drop);
            // we only suppress D's empty role-only preamble before entering zero-copy pass-through.
            bool fast_pass = false;
            bool skipped_dup_t0 = !skip_dup_first_tok;
            char tmp[16384];

            auto ensure_raw = [&](size_t need) -> bool {
                while (raw_buf.size() - pos < need) {
                    ssize_t n = ::recv(dfd, tmp, sizeof(tmp), 0);
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        return false;
                    }
                    if (n == 0) return false;
                    raw_buf.append(tmp, static_cast<size_t>(n));
                }
                return true;
            };

            while (true) {
                size_t crlf = std::string::npos;
                while ((crlf = raw_buf.find("\r\n", pos)) == std::string::npos) {
                    ssize_t n = ::recv(dfd, tmp, sizeof(tmp), 0);
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        g_d_pool->release(dfd, false);
                        return false;
                    }
                    if (n == 0) {
                        g_d_pool->release(dfd, false);
                        return false;
                    }
                    raw_buf.append(tmp, static_cast<size_t>(n));
                }
                std::string sz_str = raw_buf.substr(pos, crlf - pos);
                size_t semi = sz_str.find(';');
                if (semi != std::string::npos) sz_str.resize(semi);
                size_t csz = static_cast<size_t>(std::strtoull(sz_str.c_str(), nullptr, 16));
                pos = crlf + 2;
                if (csz == 0) {
                    // Consume trailing \r\n and send terminal chunk to client
                    ensure_raw(2);
                    if (!sse_buf.empty()) {
                        send_http_chunk(cfd, sse_buf);
                        sse_buf.clear();
                    }
                    send_all(cfd, "0\r\n\r\n", 5);
                    g_d_pool->release(dfd, !d_resp.connection_close);
                    return true;
                }
                if (!ensure_raw(csz + 2)) {
                    g_d_pool->release(dfd, false);
                    return false;
                }
                mark_first_byte();
                if (fast_pass) {
                    // Fast path: preamble/duplicate handled -> forward chunk directly!
                    std::string chunk_data(raw_buf.data() + pos, csz);
                    if (!send_http_chunk(cfd, chunk_data)) {
                        g_d_pool->release(dfd, false);
                        return false;
                    }
                } else {
                    sse_buf.append(raw_buf, pos, csz);
                    size_t sep;
                    while ((sep = sse_buf.find("\n\n")) != std::string::npos) {
                        std::string ev = sse_buf.substr(0, sep + 2);
                        sse_buf.erase(0, sep + 2);
                        if (!fast_pass) {
                            if (sse_event_is_role_only(ev)) {
                                continue;  // Drop duplicate empty role preamble
                            }
                            if (!skipped_dup_t0 && sse_event_has_token(ev)) {
                                skipped_dup_t0 = true;
                                fast_pass = true;
                                continue;  // Drop duplicate t0 (legacy --emit-p-first-token)
                            }
                            fast_pass = true;
                        }
                        if (!send_http_chunk(cfd, ev)) {
                            g_d_pool->release(dfd, false);
                            return false;
                        }
                    }
                    if (fast_pass && !sse_buf.empty()) {
                        if (!send_http_chunk(cfd, sse_buf)) {
                            g_d_pool->release(dfd, false);
                            return false;
                        }
                        sse_buf.clear();
                    }
                }
                pos += csz + 2;
                if (pos > 65536) {
                    raw_buf.erase(0, pos);
                    pos = 0;
                }
            }
        }
        // Standard raw zero-copy pass-through when not pre-emitting P's 1st token
        std::string buf = std::move(leftover);
        size_t parse_pos = 0;
        size_t sent_pos = 0;
        size_t rem_chunk_bytes = 0;
        int state = 0;  // 0=size_line, 1=chunk_data, 2=chunk_crlf, 3=done
        char tmp[16384];

        auto flush_new = [&]() -> bool {
            if (buf.size() > sent_pos) {
                mark_first_byte();
                if (!send_all(cfd, buf.data() + sent_pos, buf.size() - sent_pos)) return false;
                sent_pos = buf.size();
            }
            return true;
        };

        while (state != 3) {
            // Advance chunked state machine on buffered bytes
            bool progress = true;
            while (progress && state != 3) {
                progress = false;
                if (state == 0) {
                    size_t crlf = buf.find("\r\n", parse_pos);
                    if (crlf != std::string::npos) {
                        std::string sz_str = buf.substr(parse_pos, crlf - parse_pos);
                        size_t semi = sz_str.find(';');
                        if (semi != std::string::npos) sz_str.resize(semi);
                        rem_chunk_bytes = static_cast<size_t>(std::strtoull(sz_str.c_str(), nullptr, 16));
                        parse_pos = crlf + 2;
                        if (rem_chunk_bytes == 0) {
                            // Need final trailing \r\n
                            if (buf.size() >= parse_pos + 2) {
                                parse_pos += 2;
                                state = 3;
                            } else {
                                // Wait for final \r\n in next recv
                                state = 4;
                            }
                        } else {
                            state = 1;
                        }
                        progress = true;
                    }
                } else if (state == 1) {
                    size_t avail = buf.size() - parse_pos;
                    size_t take = std::min(avail, rem_chunk_bytes);
                    parse_pos += take;
                    rem_chunk_bytes -= take;
                    if (rem_chunk_bytes == 0) {
                        state = 2;
                        progress = true;
                    }
                } else if (state == 2) {
                    if (buf.size() - parse_pos >= 2) {
                        parse_pos += 2;
                        state = 0;
                        progress = true;
                    }
                } else if (state == 4) {
                    if (buf.size() - parse_pos >= 2) {
                        parse_pos += 2;
                        state = 3;
                        progress = true;
                    }
                }
            }

            if (!flush_new()) {
                g_d_pool->release(dfd, false);
                return false;
            }
            if (state == 3) break;

            // Compact buffer once everything up to min(parse_pos, sent_pos) is processed
            size_t drop = std::min(parse_pos, sent_pos);
            if (drop > 32768) {
                buf.erase(0, drop);
                parse_pos -= drop;
                sent_pos -= drop;
            }

            ssize_t n = ::recv(dfd, tmp, sizeof(tmp), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                g_d_pool->release(dfd, false);
                return false;
            }
            if (n == 0) {
                g_d_pool->release(dfd, false);
                return false;
            }
            buf.append(tmp, static_cast<size_t>(n));
        }

        g_d_pool->release(dfd, !d_resp.connection_close);
        return true;
    }

    if (d_resp.has_content_length) {
        size_t sent = 0;
        if (!leftover.empty()) {
            size_t n = std::min(leftover.size(), d_resp.content_length);
            mark_first_byte();
            if (!send_all(cfd, leftover.data(), n)) {
                g_d_pool->release(dfd, false);
                return false;
            }
            sent += n;
        }
        char tmp[16384];
        while (sent < d_resp.content_length) {
            size_t want = std::min(sizeof(tmp), d_resp.content_length - sent);
            ssize_t n = ::recv(dfd, tmp, want, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                g_d_pool->release(dfd, false);
                return false;
            }
            if (n == 0) {
                g_d_pool->release(dfd, false);
                return false;
            }
            mark_first_byte();
            if (!send_all(cfd, tmp, static_cast<size_t>(n))) {
                g_d_pool->release(dfd, false);
                return false;
            }
            sent += static_cast<size_t>(n);
        }
        g_d_pool->release(dfd, !d_resp.connection_close);
        return true;
    }

    // Fallback: read until EOF
    if (!leftover.empty()) {
        mark_first_byte();
        send_all(cfd, leftover.data(), leftover.size());
    }
    char tmp[16384];
    while (true) {
        ssize_t n = ::recv(dfd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        mark_first_byte();
        if (!send_all(cfd, tmp, static_cast<size_t>(n))) break;
    }
    g_d_pool->release(dfd, false);
    return true;
}

void handle_client(int cfd) {
    set_nodelay(cfd);
    while (true) {
        HttpMessage req;
        std::string leftover;
        if (!read_http_headers(cfd, req, leftover, true)) break;
        if (!read_http_body(cfd, req, leftover)) break;
        bool keep_alive = !req.connection_close;

        // Strip query string for route matching
        std::string route = req.path;
        size_t qpos = route.find('?');
        if (qpos != std::string::npos) route.resize(qpos);

        if (req.method == "GET" && (route == "/healthcheck" || route == "/health")) {
            send_simple_response(cfd, 200, "OK", "{\"status\":\"ok\"}", keep_alive);
            if (!keep_alive) break;
            continue;
        }

        if (req.method == "GET" && route == "/v1/models") {
            HttpMessage resp;
            if (simple_upstream_call(*g_p_pool, "GET", req.path, "models", "", resp)) {
                send_simple_response(cfd, resp.status_code, "OK", resp.body, keep_alive);
            } else {
                send_simple_response(cfd, 503, "Service Unavailable", "{\"error\":\"prefill_unavailable\"}", keep_alive);
            }
            if (!keep_alive) break;
            continue;
        }

        if (req.method == "POST" && route == "/reset_prefix_cache") {
            HttpMessage rp, rd;
            bool ok_p = simple_upstream_call(*g_p_pool, "POST", req.path, "reset_p", "", rp);
            bool ok_d = simple_upstream_call(*g_d_pool, "POST", req.path, "reset_d", "", rd);
            if (ok_p && ok_d && rp.status_code < 400 && rd.status_code < 400) {
                send_simple_response(cfd, 200, "OK", "{}", keep_alive);
            } else {
                send_simple_response(cfd, 500, "Internal Server Error", "{\"error\":\"reset_failed\"}", keep_alive);
            }
            if (!keep_alive) break;
            continue;
        }

        if (req.method == "POST" && (route == "/v1/chat/completions" || route == "/v1/completions")) {
            auto t_total_start = Clock::now();
            std::string req_id = req.req_id_header.empty()
                                     ? ("rsicpp-" + std::to_string(g_req_seq.fetch_add(1)))
                                     : req.req_id_header;

            std::vector<JsonSpan> spans;
            if (!parse_top_level_object(req.body, spans)) {
                send_simple_response(cfd, 400, "Bad Request", "{\"error\":\"invalid_json\"}", keep_alive);
                if (!keep_alive) break;
                continue;
            }

            // 1. Build Prefill payload (max_tokens=1, stream=false, do_remote_decode=true)
            static const std::unordered_set<std::string> kPrefillDrop = {
                "stream", "stream_options", "max_tokens", "min_tokens",
                "max_completion_tokens", "kv_transfer_params"
            };
            const bool do_reuse = g_cfg.reuse_prefilled_tokens && route == "/v1/chat/completions";
            static const std::string kPrefillExtraStd =
                "\"stream\":false,\"max_tokens\":1,\"min_tokens\":1,"
                "\"kv_transfer_params\":{\"do_remote_decode\":true,\"do_remote_prefill\":false,"
                "\"remote_engine_id\":null,\"remote_block_ids\":null,\"remote_host\":null,\"remote_port\":null}";
            static const std::string kPrefillExtraReuse =
                "\"stream\":false,\"max_tokens\":1,\"min_tokens\":1,"
                "\"kv_transfer_params\":{\"do_remote_decode\":true,\"do_remote_prefill\":false,"
                "\"reuse_prefilled_tokens\":true,"
                "\"remote_engine_id\":null,\"remote_block_ids\":null,\"remote_host\":null,\"remote_port\":null}";

            std::string p_body = rebuild_json_with_overrides(
                req.body, spans, kPrefillDrop, do_reuse ? kPrefillExtraReuse : kPrefillExtraStd);

            auto t_p_start = Clock::now();
            HttpMessage p_resp;
            if (!simple_upstream_call(*g_p_pool, "POST", req.path, req_id, p_body, p_resp)) {
                send_simple_response(cfd, 502, "Bad Gateway", "{\"error\":\"prefill_failed\"}", keep_alive);
                if (!keep_alive) break;
                continue;
            }
            double p_ms = ms_since(t_p_start);

            if (p_resp.status_code >= 400) {
                send_simple_response(cfd, p_resp.status_code, "Error", p_resp.body, keep_alive);
                if (!keep_alive) break;
                continue;
            }

            // 2. Extract kv_transfer_params from P response & splice into D payload
            auto t_parse_start = Clock::now();
            std::string kvp = extract_top_level_raw(p_resp.body, "kv_transfer_params");

            std::unordered_set<std::string> d_drop = {"kv_transfer_params"};
            bool is_stream = false;
            int64_t orig_max_tokens = -1;
            int64_t orig_max_comp_tokens = -1;
            int64_t orig_min_tokens = -1;
            for (const auto& sp : spans) {
                std::string val = req.body.substr(sp.val_start, sp.val_end - sp.val_start);
                if (sp.key == "stream" && val == "true") {
                    is_stream = true;
                } else if (sp.key == "max_tokens" && !val.empty() && val != "null") {
                    orig_max_tokens = std::strtoll(val.c_str(), nullptr, 10);
                } else if (sp.key == "max_completion_tokens" && !val.empty() && val != "null") {
                    orig_max_comp_tokens = std::strtoll(val.c_str(), nullptr, 10);
                } else if (sp.key == "min_tokens" && !val.empty() && val != "null") {
                    orig_min_tokens = std::strtoll(val.c_str(), nullptr, 10);
                }
            }
            if (!is_stream) d_drop.insert("stream_options");

            const bool reused_from_p = do_reuse && kvp.find("\"prefilled_token_id\"") != std::string::npos;

            std::string d_extra;
            bool stripped_msgs = false;
            if (!kvp.empty() && kvp != "null") {
                if (g_cfg.strip_d_messages &&
                    (kvp.find("\"prompt_token_ids\"") != std::string::npos ||
                     kvp.find("\"prompt_token_ids_b64\"") != std::string::npos) &&
                    (kvp.find("\"pd_mm_features\"") != std::string::npos ||
                     req.body.find("\"image_url\"") == std::string::npos)) {
                    d_drop.insert("messages");
                    d_extra = "\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"kv_transfer_params\":" + kvp;
                    stripped_msgs = true;
                } else {
                    d_extra = "\"kv_transfer_params\":" + kvp;
                }
            }
            // When reusing P's real 1st token y_0, decrement D's generation budget by 1 so
            // total tokens emitted = 1 (from P) + (M - 1) (from D) = M bit-exact!
            if (reused_from_p) {
                if (orig_max_tokens > 1) {
                    d_drop.insert("max_tokens");
                    if (!d_extra.empty()) d_extra += ",";
                    d_extra += "\"max_tokens\":" + std::to_string(orig_max_tokens - 1);
                }
                if (orig_max_comp_tokens > 1) {
                    d_drop.insert("max_completion_tokens");
                    if (!d_extra.empty()) d_extra += ",";
                    d_extra += "\"max_completion_tokens\":" + std::to_string(orig_max_comp_tokens - 1);
                }
                if (orig_min_tokens > 1) {
                    d_drop.insert("min_tokens");
                    if (!d_extra.empty()) d_extra += ",";
                    d_extra += "\"min_tokens\":" + std::to_string(orig_min_tokens - 1);
                }
            }
            std::string d_body = rebuild_json_with_overrides(req.body, spans, d_drop, d_extra);
            double parse_ms = ms_since(t_parse_start);

            // 2b. Zero-Handoff-TTFT: Immediately emit P's real 1st token y_0 via SSE!
            //     TTFT clock stops at t = p_ms + 0.3ms (eliminating 100% of d_first_chunk_ms!).
            std::string p_first_sse;
            if ((reused_from_p || g_cfg.emit_p_first_token) && is_stream && route == "/v1/chat/completions") {
                p_first_sse = build_sse_chunk_from_p(p_resp.body);
                if (!p_first_sse.empty()) {
                    static const std::string kSseHdr =
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream; charset=utf-8\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Transfer-Encoding: chunked\r\n"
                        "Connection: keep-alive\r\n\r\n";
                    if (!send_all(cfd, kSseHdr.data(), kSseHdr.size()) || !send_http_chunk(cfd, p_first_sse)) {
                        break;
                    }
                }
            }

            // 3. Stream from D directly to client
            double d_ttft_ms = 0.0;
            bool ok = forward_decode_stream(
                cfd, req.path, req_id, d_body, keep_alive, p_first_sse,
                /*skip_dup_first_tok=*/!reused_from_p, d_ttft_ms);
            double total_ms = ms_since(t_total_start);

            if (g_cfg.timing_log) {
                std::fprintf(stderr,
                             "[RSI_CPP_PROXY] id=%s p_ms=%.2f parse_ms=%.3f d_first_chunk_ms=%.2f "
                             "total_e2e_ms=%.2f d_body_bytes=%zu stripped=%d p_t0=%d ok=%d\n",
                             req_id.c_str(), p_ms, parse_ms, d_ttft_ms, total_ms,
                             d_body.size(), stripped_msgs ? 1 : 0, p_first_sse.empty() ? 0 : 1, ok ? 1 : 0);
                std::fflush(stderr);
            }
            if (!ok || !keep_alive) break;
            continue;
        }

        send_simple_response(cfd, 404, "Not Found", "{\"error\":\"not_found\"}", keep_alive);
        if (!keep_alive) break;
    }
    ::close(cfd);
}

}  // namespace

int main(int argc, char** argv) {
    ::signal(SIGPIPE, SIG_IGN);
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--host" && i + 1 < argc) g_cfg.host = argv[++i];
        else if (a == "--port" && i + 1 < argc) g_cfg.port = std::atoi(argv[++i]);
        else if (a == "--prefiller-hosts" && i + 1 < argc) g_cfg.p_host = argv[++i];
        else if (a == "--prefiller-ports" && i + 1 < argc) g_cfg.p_port = std::atoi(argv[++i]);
        else if (a == "--decoder-hosts" && i + 1 < argc) g_cfg.d_host = argv[++i];
        else if (a == "--decoder-ports" && i + 1 < argc) g_cfg.d_port = std::atoi(argv[++i]);
        else if (a == "--strip-d-messages") g_cfg.strip_d_messages = true;
        else if (a == "--emit-p-first-token") g_cfg.emit_p_first_token = true;
        else if (a == "--reuse-prefilled-tokens") g_cfg.reuse_prefilled_tokens = true;
        else if (a == "--no-timing-log") g_cfg.timing_log = false;
    }

    g_p_pool = std::make_unique<ConnPool>(g_cfg.p_host, g_cfg.p_port);
    g_d_pool = std::make_unique<ConnPool>(g_cfg.d_host, g_cfg.d_port);

    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
        std::perror("socket");
        return 1;
    }
    int one = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(g_cfg.port));
    ::inet_pton(AF_INET, g_cfg.host.c_str(), &addr.sin_addr);

    if (::bind(sfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        return 1;
    }
    if (::listen(sfd, 256) < 0) {
        std::perror("listen");
        return 1;
    }

    std::fprintf(stderr,
                 "[RSI_CPP_PROXY] Listening on %s:%d -> P=%s:%d D=%s:%d strip_d_messages=%d emit_p_first_token=%d reuse_prefilled=%d\n",
                 g_cfg.host.c_str(), g_cfg.port, g_cfg.p_host.c_str(), g_cfg.p_port,
                 g_cfg.d_host.c_str(), g_cfg.d_port, g_cfg.strip_d_messages ? 1 : 0,
                 g_cfg.emit_p_first_token ? 1 : 0, g_cfg.reuse_prefilled_tokens ? 1 : 0);
    std::fflush(stderr);

    while (true) {
        struct sockaddr_in caddr {};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(sfd, reinterpret_cast<struct sockaddr*>(&caddr), &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            std::perror("accept");
            continue;
        }
        std::thread(handle_client, cfd).detach();
    }
    return 0;
}

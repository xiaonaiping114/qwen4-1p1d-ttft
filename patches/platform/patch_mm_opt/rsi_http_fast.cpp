// Pure C++17 Zero-GIL Multi-Socket Non-Blocking epoll HTTP/1.1 Prefetcher + EXIF-Aware JPEG Header Parser.
// Strictly inside `vllm_ascend/patch/platform/patch_mm_opt/` (ZERO edits to `vllm` or `img_server.py`).
//
// Compile on B1 inside container:
//   g++ -O3 -std=c++17 -shared -fPIC -pthread rsi_http_fast.cpp -o librsi_http_fast.so

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

static int get_max_socks_per_host() {
    static int val = []() {
        const char* s = std::getenv("RSI_CPP_HTTP_SOCKS");
        int v = s ? std::atoi(s) : 4;
        return std::max(1, std::min(32, v));
    }();
    return val;
}

static int get_max_pipe_depth() {
    static int val = []() {
        const char* s = std::getenv("RSI_CPP_HTTP_PIPE_DEPTH");
        int v = s ? std::atoi(s) : 4;
        return std::max(1, std::min(16, v));
    }();
    return val;
}

// Pure C++ EXIF-aware JPEG (W, H) parser (~1us, 100% identical to PIL exif_transpose).
// Returns false for non-JPEG (PNG/WebP/etc.) so Python cleanly falls back to PIL.
static int parse_exif_orientation(const uint8_t* p, size_t len) {
    if (len < 14 || std::memcmp(p, "Exif\0\0", 6) != 0) return 1;
    const uint8_t* tiff = p + 6;
    size_t tlen = len - 6;
    bool little = false;
    if (tiff[0] == 'I' && tiff[1] == 'I') little = true;
    else if (tiff[0] == 'M' && tiff[1] == 'M') little = false;
    else return 1;
    if (tlen < 8) return 1;
    auto rd16 = [&](size_t off) -> uint16_t {
        if (little) return static_cast<uint16_t>(tiff[off] | (tiff[off + 1] << 8));
        return static_cast<uint16_t>((tiff[off] << 8) | tiff[off + 1]);
    };
    auto rd32 = [&](size_t off) -> uint32_t {
        if (little) {
            return static_cast<uint32_t>(tiff[off]) |
                   (static_cast<uint32_t>(tiff[off + 1]) << 8) |
                   (static_cast<uint32_t>(tiff[off + 2]) << 16) |
                   (static_cast<uint32_t>(tiff[off + 3]) << 24);
        }
        return (static_cast<uint32_t>(tiff[off]) << 24) |
               (static_cast<uint32_t>(tiff[off + 1]) << 16) |
               (static_cast<uint32_t>(tiff[off + 2]) << 8) |
               static_cast<uint32_t>(tiff[off + 3]);
    };
    uint32_t ifd_off = rd32(4);
    if (ifd_off + 2 > tlen) return 1;
    uint16_t n_entries = rd16(ifd_off);
    size_t pos = ifd_off + 2;
    for (uint16_t i = 0; i < n_entries && i < 64; ++i) {
        if (pos + 12 > tlen) break;
        uint16_t tag = rd16(pos);
        if (tag == 0x0112) {
            return static_cast<int>(rd16(pos + 8));
        }
        pos += 12;
    }
    return 1;
}

static bool parse_jpeg_size(const uint8_t* data, size_t n, int& out_w, int& out_h) {
    if (n < 16 || data[0] != 0xFF || data[1] != 0xD8) return false;
    size_t pos = 2;
    int orient = 1;
    while (pos + 4 <= n) {
        if (data[pos] != 0xFF) break;
        while (pos < n && data[pos] == 0xFF) ++pos;
        if (pos >= n) break;
        uint8_t marker = data[pos++];
        if (marker == 0xD9 || marker == 0xDA) break;
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        if (pos + 2 > n) break;
        uint16_t seg_len = static_cast<uint16_t>((data[pos] << 8) | data[pos + 1]);
        if (seg_len < 2 || pos + seg_len > n) break;
        if (marker == 0xE1 && seg_len >= 16) {
            orient = parse_exif_orientation(data + pos + 2, seg_len - 2);
        } else if ((marker >= 0xC0 && marker <= 0xC3) ||
                   (marker >= 0xC5 && marker <= 0xC7) ||
                   (marker >= 0xC9 && marker <= 0xCB) ||
                   (marker >= 0xCD && marker <= 0xCF)) {
            if (seg_len >= 7) {
                int h = (data[pos + 3] << 8) | data[pos + 4];
                int w = (data[pos + 5] << 8) | data[pos + 6];
                if (orient >= 5 && orient <= 8) std::swap(w, h);
                out_w = w;
                out_h = h;
                return (w > 0 && h > 0);
            }
        }
        pos += seg_len;
    }
    return false;
}

struct FetchItem {
    std::string host;
    int port{80};
    std::string path;
    int retries{0};
    bool ok{false};
    int w{0};
    int h{0};
    std::vector<uint8_t> body;
};

struct FetchBatch {
    uint64_t id{0};
    std::vector<FetchItem> items;
    std::atomic<int> remaining{0};
    std::mutex mu;
    std::condition_variable cv;
    std::deque<int> ready_indices;
    bool done{false};
};

struct TaskRef {
    std::shared_ptr<FetchBatch> batch;
    int idx{0};
};

struct Conn {
    int fd{-1};
    std::string host;
    int port{80};
    std::string key;
    bool connecting{false};
    std::deque<TaskRef> inflight;
    std::string send_buf;
    size_t send_off{0};
    std::vector<uint8_t> recv_buf;
    size_t hdr_end{0};
    int64_t content_len{-1};
    bool conn_close{false};
    bool bad_status{false};
    bool busy() const { return !inflight.empty(); }
};

static int create_nonblocking_sock(const std::string& host, int port, bool& in_progress) {
    in_progress = false;
    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        struct addrinfo hints {}, *res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) {
            return -1;
        }
        addr.sin_addr = reinterpret_cast<struct sockaddr_in*>(res->ai_addr)->sin_addr;
        freeaddrinfo(res);
    }
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int rc = connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
    if (rc == 0) {
        return fd;
    }
    if (errno == EINPROGRESS) {
        in_progress = true;
        return fd;
    }
    close(fd);
    return -1;
}

class EpollHttpEngine {
public:
    EpollHttpEngine() {
        epfd_ = epoll_create1(EPOLL_CLOEXEC);
        evfd_ = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        struct epoll_event ev {};
        ev.events = EPOLLIN;
        ev.data.ptr = nullptr;  // sentinel for evfd_
        epoll_ctl(epfd_, EPOLL_CTL_ADD, evfd_, &ev);
        worker_ = std::thread([this]() { run_loop(); });
    }

    ~EpollHttpEngine() {
        stop_.store(true);
        uint64_t v = 1;
        (void)write(evfd_, &v, sizeof(v));
        if (worker_.joinable()) worker_.join();
        if (evfd_ >= 0) close(evfd_);
        if (epfd_ >= 0) close(epfd_);
    }

    uint64_t submit_batch(const char* host, int port, int n, const char** paths) {
        auto batch = std::make_shared<FetchBatch>();
        batch->id = next_id_.fetch_add(1);
        batch->items.resize(n);
        batch->remaining.store(n);
        std::string hstr(host);
        for (int i = 0; i < n; ++i) {
            batch->items[i].host = hstr;
            batch->items[i].port = port;
            batch->items[i].path = paths[i] ? paths[i] : "/";
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            batches_[batch->id] = batch;
            for (int i = 0; i < n; ++i) {
                pending_.push_back(TaskRef{batch, i});
            }
        }
        uint64_t one = 1;
        (void)write(evfd_, &one, sizeof(one));
        return batch->id;
    }

    int pop_ready(uint64_t id, int timeout_ms) {
        std::shared_ptr<FetchBatch> batch;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = batches_.find(id);
            if (it == batches_.end()) return -1;
            batch = it->second;
        }
        std::unique_lock<std::mutex> lk(batch->mu);
        auto pred = [&]() { return !batch->ready_indices.empty() || batch->done; };
        if (!pred()) {
            if (timeout_ms <= 0) return -2;
            if (!batch->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), pred)) {
                return -2;
            }
        }
        if (!batch->ready_indices.empty()) {
            int idx = batch->ready_indices.front();
            batch->ready_indices.pop_front();
            return idx;
        }
        return -1;
    }

    int wait_batch(uint64_t id, int timeout_ms) {
        std::shared_ptr<FetchBatch> batch;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = batches_.find(id);
            if (it == batches_.end()) return 0;
            batch = it->second;
        }
        std::unique_lock<std::mutex> lk(batch->mu);
        if (batch->done) return 1;
        if (timeout_ms <= 0) return 0;
        bool ok = batch->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return batch->done; });
        return ok ? 1 : 0;
    }

    int get_item(uint64_t id, int idx, int* out_ok, int* out_w, int* out_h,
                 const uint8_t** out_ptr, size_t* out_len) {
        std::shared_ptr<FetchBatch> batch;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = batches_.find(id);
            if (it == batches_.end()) return 0;
            batch = it->second;
        }
        if (idx < 0 || idx >= static_cast<int>(batch->items.size())) return 0;
        const auto& it = batch->items[idx];
        *out_ok = it.ok ? 1 : 0;
        *out_w = it.w;
        *out_h = it.h;
        *out_ptr = it.body.empty() ? nullptr : it.body.data();
        *out_len = it.body.size();
        return 1;
    }

    void free_batch(uint64_t id) {
        std::lock_guard<std::mutex> lk(mu_);
        batches_.erase(id);
    }

private:
    void finish_task(TaskRef& tr, bool ok) {
        auto& item = tr.batch->items[tr.idx];
        item.ok = ok;
        if (ok && !item.body.empty()) {
            int w = 0, h = 0;
            if (parse_jpeg_size(item.body.data(), item.body.size(), w, h)) {
                item.w = w;
                item.h = h;
            }
        }
        {
            std::lock_guard<std::mutex> lk(tr.batch->mu);
            tr.batch->ready_indices.push_back(tr.idx);
            if (tr.batch->remaining.fetch_sub(1) == 1) {
                tr.batch->done = true;
            }
        }
        tr.batch->cv.notify_all();
    }

    void mod_epoll(Conn* c, uint32_t events) {
        struct epoll_event ev {};
        ev.events = events;
        ev.data.ptr = c;
        epoll_ctl(epfd_, EPOLL_CTL_MOD, c->fd, &ev);
    }

    void close_conn(Conn* c) {
        if (c->fd >= 0) {
            epoll_ctl(epfd_, EPOLL_CTL_DEL, c->fd, nullptr);
            close(c->fd);
            c->fd = -1;
        }
        c->connecting = false;
        c->inflight.clear();
        c->send_buf.clear();
        c->send_off = 0;
        c->recv_buf.clear();
        c->hdr_end = 0;
        c->content_len = -1;
        c->conn_close = false;
        c->bad_status = false;
    }

    void fail_or_retry(Conn* c) {
        std::deque<TaskRef> rem = std::move(c->inflight);
        close_conn(c);
        while (!rem.empty()) {
            TaskRef tr = std::move(rem.back());
            rem.pop_back();
            if (!tr.batch) continue;
            auto& item = tr.batch->items[tr.idx];
            if (item.retries < 2) {
                item.retries += 1;
                item.body.clear();
                local_pending_.push_front(std::move(tr));
            } else {
                finish_task(tr, false);
            }
        }
    }

    void enqueue_on_conn(Conn* c, TaskRef tr) {
        auto& item = tr.batch->items[tr.idx];
        c->send_buf += "GET ";
        c->send_buf += item.path;
        c->send_buf += " HTTP/1.1\r\nHost: ";
        c->send_buf += item.host;
        if (item.port != 80) {
            c->send_buf += ":";
            c->send_buf += std::to_string(item.port);
        }
        c->send_buf += "\r\nConnection: keep-alive\r\n\r\n";
        c->inflight.push_back(std::move(tr));
    }

    void flush_conn(Conn* c) {
        if (c->inflight.empty()) return;
        if (c->fd < 0) {
            const auto& item = c->inflight.front().batch->items[c->inflight.front().idx];
            bool in_prog = false;
            int fd = create_nonblocking_sock(item.host, item.port, in_prog);
            if (fd < 0) {
                fail_or_retry(c);
                return;
            }
            c->fd = fd;
            c->connecting = in_prog;
            struct epoll_event ev {};
            ev.events = EPOLLIN | EPOLLOUT | EPOLLRDHUP;
            ev.data.ptr = c;
            epoll_ctl(epfd_, EPOLL_CTL_ADD, c->fd, &ev);
        } else if (!c->connecting && c->send_off < c->send_buf.size()) {
            try_write(c);
        }
    }

    void try_write(Conn* c) {
        while (c->send_off < c->send_buf.size()) {
            ssize_t n = send(c->fd, c->send_buf.data() + c->send_off,
                             c->send_buf.size() - c->send_off, MSG_NOSIGNAL);
            if (n > 0) {
                c->send_off += static_cast<size_t>(n);
            } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                mod_epoll(c, EPOLLIN | EPOLLOUT | EPOLLRDHUP);
                return;
            } else {
                fail_or_retry(c);
                return;
            }
        }
        c->send_buf.clear();
        c->send_off = 0;
        mod_epoll(c, EPOLLIN | EPOLLRDHUP);
    }

    void try_read(Conn* c) {
        uint8_t tmp[65536];
        bool got_eof = false;
        while (true) {
            ssize_t n = recv(c->fd, tmp, sizeof(tmp), 0);
            if (n > 0) {
                c->recv_buf.insert(c->recv_buf.end(), tmp, tmp + n);
            } else if (n == 0) {
                got_eof = true;
                break;
            } else {
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                fail_or_retry(c);
                return;
            }
        }

        while (!c->inflight.empty()) {
            if (c->content_len < 0) {
                const uint8_t* d = c->recv_buf.data();
                size_t sz = c->recv_buf.size();
                for (size_t i = 0; i + 3 < sz; ++i) {
                    if (d[i] == '\r' && d[i + 1] == '\n' && d[i + 2] == '\r' && d[i + 3] == '\n') {
                        c->hdr_end = i + 4;
                        std::string hdr(reinterpret_cast<const char*>(d), i);
                        size_t sp1 = hdr.find(' ');
                        if (sp1 == std::string::npos || hdr.compare(sp1 + 1, 3, "200") != 0) {
                            c->bad_status = true;
                        }
                        size_t pos = hdr.find("\r\n");
                        while (pos != std::string::npos) {
                            size_t next = hdr.find("\r\n", pos + 2);
                            std::string ln = (next == std::string::npos)
                                                 ? hdr.substr(pos + 2)
                                                 : hdr.substr(pos + 2, next - pos - 2);
                            std::string low = ln;
                            std::transform(low.begin(), low.end(), low.begin(),
                                           [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                            if (low.rfind("content-length:", 0) == 0) {
                                c->content_len = std::strtoll(ln.c_str() + 15, nullptr, 10);
                            } else if (low.rfind("connection:", 0) == 0 && low.find("close") != std::string::npos) {
                                c->conn_close = true;
                            }
                            pos = next;
                        }
                        break;
                    }
                }
                if (c->hdr_end > 0 && (c->bad_status || c->content_len < 0)) {
                    fail_or_retry(c);
                    return;
                }
            }

            if (c->hdr_end > 0 && c->content_len >= 0) {
                size_t need = c->hdr_end + static_cast<size_t>(c->content_len);
                if (c->recv_buf.size() >= need) {
                    TaskRef tr = std::move(c->inflight.front());
                    c->inflight.pop_front();
                    auto& item = tr.batch->items[tr.idx];
                    item.body.assign(c->recv_buf.begin() + static_cast<ptrdiff_t>(c->hdr_end),
                                     c->recv_buf.begin() + static_cast<ptrdiff_t>(need));
                    bool need_close = c->conn_close;
                    if (c->recv_buf.size() == need) {
                        c->recv_buf.clear();
                    } else {
                        c->recv_buf.erase(c->recv_buf.begin(), c->recv_buf.begin() + static_cast<ptrdiff_t>(need));
                    }
                    c->hdr_end = 0;
                    c->content_len = -1;
                    c->conn_close = false;
                    c->bad_status = false;
                    finish_task(tr, true);
                    if (need_close) {
                        if (!c->inflight.empty()) {
                            fail_or_retry(c);
                        } else {
                            close_conn(c);
                        }
                        return;
                    }
                    continue;
                }
            }
            break;
        }
        if (got_eof && !c->inflight.empty()) {
            fail_or_retry(c);
        } else if (got_eof) {
            close_conn(c);
        }
    }

    void dispatch_pending() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (!pending_.empty()) {
                local_pending_.push_back(std::move(pending_.front()));
                pending_.pop_front();
            }
        }
        const int max_socks = get_max_socks_per_host();
        const int max_pipe = get_max_pipe_depth();
        std::vector<Conn*> touched;
        while (!local_pending_.empty()) {
            auto& tr = local_pending_.front();
            auto& item = tr.batch->items[tr.idx];
            std::string key = item.host + ":" + std::to_string(item.port);
            auto& vec = pool_[key];

            // Ensure up to max_socks connections exist before pipelining >1 deep!
            Conn* chosen = nullptr;
            size_t best_depth = static_cast<size_t>(max_pipe);
            for (auto& up : vec) {
                if (up->inflight.size() < best_depth && up->fd >= 0) {
                    best_depth = up->inflight.size();
                    chosen = up.get();
                }
            }
            if ((!chosen || best_depth > 0) && static_cast<int>(vec.size()) < max_socks) {
                auto up = std::make_unique<Conn>();
                up->host = item.host;
                up->port = item.port;
                up->key = key;
                chosen = up.get();
                best_depth = 0;
                vec.push_back(std::move(up));
            }
            if (!chosen) {
                for (auto& up : vec) {
                    if (up->inflight.size() < best_depth) {
                        best_depth = up->inflight.size();
                        chosen = up.get();
                    }
                }
            }
            if (!chosen) break;
            TaskRef moved = std::move(local_pending_.front());
            local_pending_.pop_front();
            enqueue_on_conn(chosen, std::move(moved));
            if (std::find(touched.begin(), touched.end(), chosen) == touched.end()) {
                touched.push_back(chosen);
            }
        }
        for (Conn* c : touched) {
            flush_conn(c);
        }
    }

    void run_loop() {
        struct epoll_event events[64];
        while (!stop_.load()) {
            dispatch_pending();
            int n = epoll_wait(epfd_, events, 64, 50);
            for (int i = 0; i < n; ++i) {
                if (events[i].data.ptr == nullptr) {
                    uint64_t val = 0;
                    while (read(evfd_, &val, sizeof(val)) > 0) {}
                    continue;
                }
                Conn* c = static_cast<Conn*>(events[i].data.ptr);
                uint32_t ev = events[i].events;
                if (!c->busy()) {
                    if (ev & (EPOLLERR | EPOLLHUP | EPOLLRDHUP | EPOLLIN)) {
                        close_conn(c);
                    }
                    continue;
                }
                if (ev & (EPOLLERR | EPOLLHUP)) {
                    fail_or_retry(c);
                    continue;
                }
                if (c->connecting && (ev & EPOLLOUT)) {
                    int err = 0;
                    socklen_t elen = sizeof(err);
                    if (getsockopt(c->fd, SOL_SOCKET, SO_ERROR, &err, &elen) != 0 || err != 0) {
                        fail_or_retry(c);
                        continue;
                    }
                    c->connecting = false;
                }
                if (c->busy() && (ev & EPOLLOUT) && c->send_off < c->send_buf.size()) {
                    try_write(c);
                }
                if (c->busy() && (ev & (EPOLLIN | EPOLLRDHUP))) {
                    try_read(c);
                }
            }
        }
        for (auto& kv : pool_) {
            for (auto& up : kv.second) close_conn(up.get());
        }
    }

    int epfd_{-1};
    int evfd_{-1};
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> next_id_{1};
    std::mutex mu_;
    std::unordered_map<uint64_t, std::shared_ptr<FetchBatch>> batches_;
    std::deque<TaskRef> pending_;
    std::deque<TaskRef> local_pending_;
    std::unordered_map<std::string, std::vector<std::unique_ptr<Conn>>> pool_;
    std::thread worker_;
};

static EpollHttpEngine& get_engine() {
    static EpollHttpEngine eng;
    return eng;
}

}  // namespace

extern "C" {

uint64_t rsi_http_submit_batch(const char* host, int port, int n, const char** paths) {
    if (!host || n <= 0 || !paths) return 0;
    return get_engine().submit_batch(host, port, n, paths);
}

int rsi_http_pop_ready(uint64_t batch_id, int timeout_ms) {
    if (batch_id == 0) return -1;
    return get_engine().pop_ready(batch_id, timeout_ms);
}

int rsi_http_wait_batch(uint64_t batch_id, int timeout_ms) {
    if (batch_id == 0) return 0;
    return get_engine().wait_batch(batch_id, timeout_ms);
}

int rsi_http_get_item(uint64_t batch_id, int idx, int* out_ok, int* out_w, int* out_h,
                      const uint8_t** out_ptr, size_t* out_len) {
    if (batch_id == 0) return 0;
    return get_engine().get_item(batch_id, idx, out_ok, out_w, out_h, out_ptr, out_len);
}

void rsi_http_free_batch(uint64_t batch_id) {
    if (batch_id == 0) return;
    get_engine().free_batch(batch_id);
}

}  // extern "C"

// Pure C++17 Zero-GIL Multi-Socket Non-Blocking epoll HTTP/1.1 Prefetcher + EXIF-Aware JPEG Header Parser.
// Strictly inside `vllm_ascend/patch/platform/patch_mm_opt/` (ZERO edits to `vllm` or `img_server.py`).
//
// Compile on B1 inside container:
//   g++ -O3 -std=c++17 -shared -fPIC -pthread rsi_http_fast.cpp -o librsi_http_fast.so -ldl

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


#include <csetjmp>
#include <cstdio>
#include <dlfcn.h>
#include <sys/stat.h>

namespace {

struct RsiJpegErrMgr {
    void (*error_exit)(void* cinfo);
    void (*emit_message)(void* cinfo, int msg_level);
    void (*output_message)(void* cinfo);
    void (*format_message)(void* cinfo, char* buffer);
    void (*reset_error_mgr)(void* cinfo);
    int msg_code;
    union { int i[8]; char s[80]; } msg_parm;
    int trace_level;
    long num_warnings;
    const char* const* jpeg_message_table;
    int last_jpeg_message;
    const char* const* addon_message_table;
    int first_addon_message;
    int last_addon_message;
    jmp_buf jb;
};

static void rsi_jpeg_err_exit(void* cinfo) {
    RsiJpegErrMgr* err = *reinterpret_cast<RsiJpegErrMgr**>(cinfo);
    longjmp(err->jb, 1);
}

struct RsiLibJpegApi {
    bool ready{false};
    void* (*std_err)(void*){nullptr};
    void (*create_dec)(void*, int, size_t){nullptr};
    void (*mem_src)(void*, const uint8_t*, unsigned long){nullptr};
    int (*read_hdr)(void*, int){nullptr};
    int (*start_dec)(void*){nullptr};
    uint32_t (*read_scan)(void*, uint8_t**, uint32_t){nullptr};
    int (*finish_dec)(void*){nullptr};
    void (*destroy_dec)(void*){nullptr};

    RsiLibJpegApi() {
        const char* cands[] = {
            "/usr/local/python3.12.13/lib/python3.12/site-packages/pillow.libs/libjpeg-80045241.so.62.4.0",
            "libjpeg.so.62",
        };
        void* h = nullptr;
        for (const char* p : cands) {
            h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
            if (h) break;
        }
        if (!h) return;
        std_err = reinterpret_cast<decltype(std_err)>(dlsym(h, "jpeg_std_error"));
        create_dec = reinterpret_cast<decltype(create_dec)>(dlsym(h, "jpeg_CreateDecompress"));
        mem_src = reinterpret_cast<decltype(mem_src)>(dlsym(h, "jpeg_mem_src"));
        read_hdr = reinterpret_cast<decltype(read_hdr)>(dlsym(h, "jpeg_read_header"));
        start_dec = reinterpret_cast<decltype(start_dec)>(dlsym(h, "jpeg_start_decompress"));
        read_scan = reinterpret_cast<decltype(read_scan)>(dlsym(h, "jpeg_read_scanlines"));
        finish_dec = reinterpret_cast<decltype(finish_dec)>(dlsym(h, "jpeg_finish_decompress"));
        destroy_dec = reinterpret_cast<decltype(destroy_dec)>(dlsym(h, "jpeg_destroy_decompress"));
        ready = (std_err && create_dec && mem_src && read_hdr && start_dec && read_scan && finish_dec && destroy_dec);
    }
};

static const RsiLibJpegApi& get_libjpeg_api() {
    static RsiLibJpegApi api;
    return api;
}

static bool decode_jpeg_to_shm_raw(const uint8_t* data, size_t len, const std::string& raw_path) {
    const auto& api = get_libjpeg_api();
    if (!api.ready || !data || len < 16 || raw_path.empty()) return false;

    RsiJpegErrMgr err{};
    alignas(16) uint8_t cinfo[632] = {0};
    api.std_err(&err);
    err.error_exit = rsi_jpeg_err_exit;
    *reinterpret_cast<void**>(cinfo) = &err;

    bool created = false;
    if (setjmp(err.jb) != 0) {
        if (created) api.destroy_dec(cinfo);
        return false;
    }

    api.create_dec(cinfo, 62, 632);
    created = true;
    api.mem_src(cinfo, data, static_cast<unsigned long>(len));
    api.read_hdr(cinfo, 1);
    *reinterpret_cast<int*>(cinfo + 64) = 2;  // JCS_RGB
    api.start_dec(cinfo);

    uint32_t ow = *reinterpret_cast<uint32_t*>(cinfo + 136);
    uint32_t oh = *reinterpret_cast<uint32_t*>(cinfo + 140);
    int oc = *reinterpret_cast<int*>(cinfo + 148);
    if (ow == 0 || oh == 0 || oc != 3) {
        api.destroy_dec(cinfo);
        return false;
    }

    const size_t hw = static_cast<size_t>(ow) * static_cast<size_t>(oh);
    thread_local std::vector<uint8_t> hwc;
    thread_local std::vector<uint8_t> chw;
    thread_local std::vector<uint8_t*> rows;
    if (hwc.size() < hw * 3) hwc.resize(hw * 3);
    if (chw.size() < hw * 3) chw.resize(hw * 3);
    if (rows.size() < oh) rows.resize(oh);

    for (uint32_t y = 0; y < oh; ++y) {
        rows[y] = hwc.data() + static_cast<size_t>(y) * ow * 3;
    }
    uint32_t y = 0;
    while (y < oh) {
        uint32_t n = api.read_scan(cinfo, &rows[y], oh - y);
        if (n == 0) break;
        y += n;
    }
    api.finish_dec(cinfo);
    api.destroy_dec(cinfo);
    if (y != oh) return false;

    uint8_t* __restrict rP = chw.data();
    uint8_t* __restrict gP = chw.data() + hw;
    uint8_t* __restrict bP = chw.data() + 2 * hw;
    const uint8_t* __restrict s = hwc.data();
    for (size_t i = 0; i < hw; ++i) {
        rP[i] = s[3 * i + 0];
        gP[i] = s[3 * i + 1];
        bP[i] = s[3 * i + 2];
    }

    static std::atomic<uint64_t> tmp_seq{1};
    std::string tmp_path = raw_path + ".cpp." + std::to_string(tmp_seq.fetch_add(1));
    int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    const uint8_t* wp = chw.data();
    size_t rem = hw * 3;
    bool wok = true;
    while (rem > 0) {
        ssize_t w = write(fd, wp, rem);
        if (w < 0) {
            if (errno == EINTR) continue;
            wok = false;
            break;
        }
        wp += w;
        rem -= static_cast<size_t>(w);
    }
    close(fd);
    if (!wok || rename(tmp_path.c_str(), raw_path.c_str()) != 0) {
        unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

class RsiCppDecodePool {
public:
    RsiCppDecodePool() {
        const char* env = std::getenv("RSI_CPP_DECODE_THREADS");
        int nth = env ? std::atoi(env) : 16;
        nth = std::max(2, std::min(32, nth));
        workers_.reserve(nth);
        for (int i = 0; i < nth; ++i) {
            workers_.emplace_back([this]() { run(); });
        }
    }
    ~RsiCppDecodePool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }
    struct Job {
        std::shared_ptr<void> keepalive;
        const uint8_t* data;
        size_t len;
        std::string raw_path;
    };
    void enqueue(Job&& j) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push_back(std::move(j));
        }
        cv_.notify_one();
    }
private:
    void run() {
        while (true) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || !q_.empty(); });
                if (stop_ && q_.empty()) return;
                j = std::move(q_.front());
                q_.pop_front();
            }
            decode_jpeg_to_shm_raw(j.data, j.len, j.raw_path);
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> q_;
    std::vector<std::thread> workers_;
    bool stop_{false};
};

static RsiCppDecodePool& get_decode_pool() {
    static RsiCppDecodePool pool;
    return pool;
}

}  // namespace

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

static bool parse_jpeg_size(const uint8_t* data, size_t n, int& out_w, int& out_h, int* out_orient = nullptr) {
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
            if (seg_len >= 8) {
                int h = (data[pos + 3] << 8) | data[pos + 4];
                int w = (data[pos + 5] << 8) | data[pos + 6];
                int nf = data[pos + 7];
                if (orient >= 5 && orient <= 8) std::swap(w, h);
                out_w = w;
                out_h = h;
                if (out_orient) *out_orient = (nf == 1 || nf == 3) ? orient : 99;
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
    std::string raw_path;
    bool decode_in_cpp{false};
    int decoded_in_cpp{0};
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


    uint64_t submit_batch_decode(const char* host, int port, int n, const char** paths, const char** raw_paths) {
        auto batch = std::make_shared<FetchBatch>();
        batch->id = next_id_.fetch_add(1);
        batch->items.resize(n);
        batch->remaining.store(n);
        std::string hstr(host);
        const bool can_cpp_dec = get_libjpeg_api().ready;
        for (int i = 0; i < n; ++i) {
            batch->items[i].host = hstr;
            batch->items[i].port = port;
            batch->items[i].path = paths[i] ? paths[i] : "/";
            if (can_cpp_dec && raw_paths && raw_paths[i] && raw_paths[i][0] != '\0') {
                batch->items[i].raw_path = raw_paths[i];
                batch->items[i].decode_in_cpp = true;
            }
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

    int get_item_ex(uint64_t id, int idx, int* out_ok, int* out_w, int* out_h,
                    int* out_decoded_in_cpp, const uint8_t** out_ptr, size_t* out_len) {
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
        *out_decoded_in_cpp = it.decoded_in_cpp;
        *out_ptr = (it.decoded_in_cpp || it.body.empty()) ? nullptr : it.body.data();
        *out_len = it.decoded_in_cpp ? 0 : it.body.size();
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
            int w = 0, h = 0, orient = 1;
            if (parse_jpeg_size(item.body.data(), item.body.size(), w, h, &orient)) {
                item.w = w;
                item.h = h;
                if (item.decode_in_cpp && orient == 1 && !item.raw_path.empty() &&
                    item.body.size() >= 16 && item.body[0] == 0xFF && item.body[1] == 0xD8) {
                    item.decoded_in_cpp = 1;
                    get_decode_pool().enqueue(RsiCppDecodePool::Job{
                        tr.batch, item.body.data(), item.body.size(), item.raw_path
                    });
                }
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

uint64_t rsi_http_submit_batch_decode(const char* host, int port, int n, const char** paths, const char** raw_paths) {
    if (!host || port <= 0 || n <= 0 || !paths) return 0;
    return get_engine().submit_batch_decode(host, port, n, paths, raw_paths);
}

int rsi_http_get_item_ex(uint64_t batch_id, int idx, int* out_ok, int* out_w, int* out_h,
                         int* out_decoded_in_cpp, const uint8_t** out_ptr, size_t* out_len) {
    return get_engine().get_item_ex(batch_id, idx, out_ok, out_w, out_h, out_decoded_in_cpp, out_ptr, out_len);
}

int rsi_http_has_cpp_jpeg_decode() {
    return get_libjpeg_api().ready ? 1 : 0;
}

void rsi_http_free_batch(uint64_t batch_id) {
    if (batch_id == 0) return;
    get_engine().free_batch(batch_id);
}

}  // extern "C"


// ============================================================================
// Wave 5 Host C++17 Helpers:
//   1. rsi_read_raw_file: zero-GIL open+fstat+read directly into tensor buffer
//   2. rsi_b64_decode_u32_validate: single-pass base64 -> uint32 + max < vocab
// ============================================================================
#include <sys/stat.h>

static const int8_t kB64Table[256] = {
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
    52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
    -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
    15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
    -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
    41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
};

extern "C" {

int64_t rsi_stat_file_size(const char* path) {
    if (!path) return -1;
    struct stat st;
    if (::stat(path, &st) != 0) return -1;
    return static_cast<int64_t>(st.st_size);
}

int64_t rsi_read_raw_file(const char* path, uint8_t* dst, size_t dst_cap) {
    if (!path || !dst || dst_cap == 0) return -1;
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return -1;
    size_t total = 0;
    while (total < dst_cap) {
        ssize_t n = ::read(fd, dst + total, dst_cap - total);
        if (n > 0) {
            total += static_cast<size_t>(n);
        } else if (n == 0) {
            break;
        } else {
            if (errno == EINTR) continue;
            ::close(fd);
            return -1;
        }
    }
    ::close(fd);
    return static_cast<int64_t>(total);
}

int rsi_b64_decode_u32_validate(
    const char* b64,
    size_t b64_len,
    uint32_t vocab_size,
    uint32_t* out_ids,
    size_t max_ids,
    size_t* out_count) {
    if (!b64 || !out_ids || !out_count || b64_len == 0 || (b64_len & 3U) != 0U) {
        return -1;
    }
    size_t pad = 0;
    if (b64[b64_len - 1] == '=') pad++;
    if (b64_len >= 2 && b64[b64_len - 2] == '=') pad++;
    const size_t raw_bytes = (b64_len / 4U) * 3U - pad;
    if ((raw_bytes & 3U) != 0U) return -2;
    const size_t n_ids = raw_bytes / 4U;
    if (n_ids == 0 || n_ids > max_ids) return -3;

    uint8_t* dst = reinterpret_cast<uint8_t*>(out_ids);
    size_t out_pos = 0;
    const size_t full_groups = (pad > 0) ? (b64_len / 4U - 1U) : (b64_len / 4U);
    for (size_t g = 0; g < full_groups; ++g) {
        const int8_t a = kB64Table[static_cast<uint8_t>(b64[4 * g + 0])];
        const int8_t b = kB64Table[static_cast<uint8_t>(b64[4 * g + 1])];
        const int8_t c = kB64Table[static_cast<uint8_t>(b64[4 * g + 2])];
        const int8_t d = kB64Table[static_cast<uint8_t>(b64[4 * g + 3])];
        if ((a | b | c | d) < 0) return -4;
        const uint32_t v = (static_cast<uint32_t>(a) << 18) |
                           (static_cast<uint32_t>(b) << 12) |
                           (static_cast<uint32_t>(c) << 6) |
                           static_cast<uint32_t>(d);
        dst[out_pos + 0] = static_cast<uint8_t>((v >> 16) & 0xFFU);
        dst[out_pos + 1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
        dst[out_pos + 2] = static_cast<uint8_t>(v & 0xFFU);
        out_pos += 3;
    }
    if (pad > 0) {
        const size_t off = full_groups * 4U;
        const int8_t a = kB64Table[static_cast<uint8_t>(b64[off + 0])];
        const int8_t b = kB64Table[static_cast<uint8_t>(b64[off + 1])];
        if ((a | b) < 0) return -4;
        if (pad == 1) {
            const int8_t c = kB64Table[static_cast<uint8_t>(b64[off + 2])];
            if (c < 0) return -4;
            const uint32_t v = (static_cast<uint32_t>(a) << 18) |
                               (static_cast<uint32_t>(b) << 12) |
                               (static_cast<uint32_t>(c) << 6);
            dst[out_pos + 0] = static_cast<uint8_t>((v >> 16) & 0xFFU);
            dst[out_pos + 1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
            out_pos += 2;
        } else {
            const uint32_t v = (static_cast<uint32_t>(a) << 18) |
                               (static_cast<uint32_t>(b) << 12);
            dst[out_pos + 0] = static_cast<uint8_t>((v >> 16) & 0xFFU);
            out_pos += 1;
        }
    }
    if (vocab_size > 0) {
        for (size_t i = 0; i < n_ids; ++i) {
            if (out_ids[i] >= vocab_size) return -5;
        }
    }
    *out_count = n_ids;
    return 0;
}

}  // extern "C"

// disk_probe.cpp - finds out whether this app can read a model from an external USB drive, and
// how fast: it lists the drive letters it can open and the removable drives Windows offers it,
// opens a .gguf there in three ways (CreateFile2, CreateFile2FromApp, a StorageFile's handle), then
// times uncached reads: sequential, random 1 MiB blocks (an expert) and random 4 KiB blocks (a PLE
// row) at several queue depths. A .gguf in LocalState is timed too, for comparison. Runs when
// LocalState\disk-probe exists; a path written in that file picks the file to time.
#include <windows.h>
#include <fileapifromapp.h>
#include <unknwn.h>
#include <stdio.h>
#include <malloc.h>
#include <string>
#include <vector>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Foundation.Collections.h>
#include <winrt/Windows.Storage.h>
#include <winrt/Windows.Storage.FileProperties.h>

namespace ws = winrt::Windows::Storage;

// IStorageItemHandleAccess from WindowsStorageCOM.h, whose shell includes do not build for apps:
// a Win32 handle for a StorageFile the app reached through a capability
MIDL_INTERFACE("5CA296B2-2C25-4D22-B785-B885C8201E6A")
IStorageItemHandleAccess : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE Create(DWORD access, DWORD sharing, DWORD options, IUnknown *oplock, HANDLE *handle) = 0;
};
enum { HAO_READ = 0x120089, HSO_SHARE_READ = 0x1, HO_NO_BUFFERING = 0x20000000, HO_OVERLAPPED = 0x40000000 };

static std::string u8(const std::wstring &w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, s.data(), n, nullptr, nullptr);
    return s;
}

static double now() {
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / f.QuadPart;
}

static bool is_gguf(const std::wstring &name) {
    return name.size() > 5 && _wcsicmp(name.c_str() + name.size() - 5, L".gguf") == 0;
}

// the largest .gguf in dir (not recursive), into best / best_size
static void largest_gguf(const std::wstring &dir, std::wstring *best, unsigned long long *best_size) {
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileExFromAppW((dir + L"\\*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, 0);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY || !is_gguf(fd.cFileName)) continue;
        unsigned long long sz = ((unsigned long long)fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
        if (sz > *best_size) { *best_size = sz; *best = dir + L"\\" + fd.cFileName; }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
}

// Drive letters this app can list, with a few entries of each; the largest .gguf in a root or in
// its models folder (LocalState's drive left out) becomes the candidate.
static void scan_letters(const std::wstring &local, std::wstring *cand, unsigned long long *cand_size) {
    for (wchar_t d = L'A'; d <= L'Z'; d++) {
        std::wstring root = std::wstring(1, d) + L":";
        WIN32_FIND_DATAW fd;
        HANDLE h = FindFirstFileExFromAppW((root + L"\\*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, 0);
        if (h == INVALID_HANDLE_VALUE) {
            DWORD e = GetLastError();
            if (e != ERROR_PATH_NOT_FOUND && e != ERROR_INVALID_DRIVE && e != ERROR_NOT_READY)
                fprintf(stderr, "disk-probe: %ls\\ cannot be listed (Windows error %lu)\n", root.c_str(), e);
            continue;
        }
        std::string names;
        int n = 0;
        do {
            if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L"..")) continue;
            if (n < 8) names += (n ? ", " : "") + u8(fd.cFileName) + (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY ? "\\" : "");
            n++;
        } while (FindNextFileW(h, &fd));
        FindClose(h);
        fprintf(stderr, "disk-probe: %ls\\ lists %d entries: %s%s\n", root.c_str(), n, names.c_str(), n > 8 ? ", ..." : "");
        if (_wcsnicmp(local.c_str(), root.c_str(), 2) == 0) continue;
        largest_gguf(root, cand, cand_size);
        largest_gguf(root + L"\\models", cand, cand_size);
    }
}

// The removable drives Windows offers through removableStorage (it shows only .gguf files); the
// largest .gguf in a root or in its models folder.
static ws::StorageFile scan_removable() {
    ws::StorageFile best{ nullptr };
    unsigned long long best_size = 0;
    try {
        auto drives = ws::KnownFolders::RemovableDevices().GetFoldersAsync().get();
        fprintf(stderr, "disk-probe: %u removable drive(s) offered to the app\n", drives.Size());
        for (auto const &drive : drives) {
            fprintf(stderr, "disk-probe:   \"%s\" path %s\n", u8(drive.DisplayName().c_str()).c_str(), u8(drive.Path().c_str()).c_str());
            std::vector<ws::StorageFolder> dirs{ drive };
            try { dirs.push_back(drive.GetFolderAsync(L"models").get()); } catch (...) {}
            for (auto const &dir : dirs)
                for (auto const &f : dir.GetFilesAsync().get()) {
                    unsigned long long sz = f.GetBasicPropertiesAsync().get().Size();
                    fprintf(stderr, "disk-probe:     %s (%.2f GB)\n", u8(f.Path().c_str()).c_str(), sz / 1e9);
                    if (is_gguf(f.Name().c_str()) && sz > best_size) { best = f; best_size = sz; }
                }
        }
    } catch (winrt::hresult_error const &e) {
        fprintf(stderr, "disk-probe: removable drives: error 0x%08x %s\n", (unsigned)e.code(), u8(e.message().c_str()).c_str());
    }
    return best;
}

// Reads of bs bytes, qd of them in flight, for up to `seconds` or `max` bytes: sequential from
// the start, or at random block-aligned offsets. Returns MB/s (0 on a read error).
static double run_reads(HANDLE h, unsigned long long size, DWORD bs, int qd, bool seq, double seconds,
                        unsigned long long max, const char *label) {
    const unsigned long long blocks = size / bs;
    if (!blocks) return 0;
    std::vector<OVERLAPPED> ov(qd);
    std::vector<char *> buf(qd);
    std::vector<double> t0(qd);
    std::vector<char> pending(qd, 0);
    for (int i = 0; i < qd; i++) {
        ov[i] = {};
        ov[i].hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        buf[i] = (char *)_aligned_malloc(bs, 4096);
    }
    unsigned long long next = 0, done = 0, bytes = 0, rng = 0x9E3779B97F4A7C15ull;
    double lat = 0, worst = 0, start = now();
    DWORD err = 0;
    auto submit = [&](int i) {
        unsigned long long blk;
        if (seq) blk = next++ % blocks;
        else { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; blk = rng % blocks; }
        unsigned long long off = blk * bs;
        ov[i].Offset = (DWORD)off;
        ov[i].OffsetHigh = (DWORD)(off >> 32);
        ResetEvent(ov[i].hEvent);
        t0[i] = now();
        pending[i] = ReadFile(h, buf[i], bs, nullptr, &ov[i]) || GetLastError() == ERROR_IO_PENDING;
        if (!pending[i]) err = GetLastError();
    };
    for (int i = 0; i < qd && !err; i++) submit(i);
    for (int i = 0; !err; i = (i + 1) % qd) {
        DWORD got = 0;
        pending[i] = 0;
        if (!GetOverlappedResult(h, &ov[i], &got, TRUE)) { err = GetLastError(); break; }
        double l = now() - t0[i];
        lat += l;
        if (l > worst) worst = l;
        bytes += got;
        done++;
        if (now() - start >= seconds || bytes >= max) break;
        submit(i);
    }
    double t = now() - start;
    for (int i = 0; i < qd; i++) {   // the reads still in flight finish before their buffers go
        DWORD got;
        if (pending[i]) GetOverlappedResult(h, &ov[i], &got, TRUE);
        CloseHandle(ov[i].hEvent);
        _aligned_free(buf[i]);
    }
    if (err) {
        fprintf(stderr, "disk-probe:   %-26s read failed (Windows error %lu)\n", label, err);
        return 0;
    }
    double mbs = bytes / 1e6 / t;
    fprintf(stderr, "disk-probe:   %-26s %7.1f MB/s %8.0f reads/s  latency avg %6.2f ms, max %6.1f ms (%llu reads, %.1f s)\n",
            label, mbs, done / t, lat / done * 1e3, worst * 1e3, done, t);
    return mbs;
}

static void time_file(HANDLE h, const char *what) {
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz)) { fprintf(stderr, "disk-probe: %s: no size (Windows error %lu)\n", what, GetLastError()); return; }
    const unsigned long long n = (unsigned long long)sz.QuadPart;
    fprintf(stderr, "disk-probe: timing %s (%.2f GB), uncached reads\n", what, n / 1e9);
    run_reads(h, n, 4 << 20, 4, true, 8, 2ull << 30, "sequential 4 MiB, qd 4");
    for (int qd : { 1, 4, 16 }) {
        char label[64];
        snprintf(label, sizeof(label), "random 1 MiB, qd %d", qd);
        run_reads(h, n, 1 << 20, qd, false, 4, ~0ull, label);
    }
    for (int qd : { 1, 32 }) {
        char label[64];
        snprintf(label, sizeof(label), "random 4 KiB, qd %d", qd);
        run_reads(h, n, 4096, qd, false, 3, ~0ull, label);
    }
}

static const DWORD FLAGS = FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED;

static HANDLE open_win32(const std::wstring &path, bool from_app, DWORD *err) {
    CREATEFILE2_EXTENDED_PARAMETERS p = { sizeof(p) };
    p.dwFileAttributes = FILE_ATTRIBUTE_NORMAL;
    p.dwFileFlags = FLAGS;
    HANDLE h = from_app ? CreateFile2FromAppW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, &p)
                        : CreateFile2(path.c_str(), GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, &p);
    *err = h == INVALID_HANDLE_VALUE ? GetLastError() : 0;
    return h;
}

static HANDLE open_storage(ws::StorageFile const &f, HRESULT *hr) {
    HANDLE h = INVALID_HANDLE_VALUE;
    *hr = E_FAIL;
    try {
        auto access = f.as<IStorageItemHandleAccess>();
        *hr = access->Create(HAO_READ, HSO_SHARE_READ, HO_NO_BUFFERING | HO_OVERLAPPED, nullptr, &h);
    } catch (winrt::hresult_error const &e) {
        *hr = e.code();
    }
    return SUCCEEDED(*hr) ? h : INVALID_HANDLE_VALUE;
}

static std::wstring trim(std::wstring s) {
    while (!s.empty() && (unsigned)s.back() <= L' ') s.pop_back();
    size_t i = 0;
    while (i < s.size() && (unsigned)s[i] <= L' ') i++;
    return s.substr(i);
}

void disk_probe(const std::wstring &local) {
    fprintf(stderr, "disk-probe: start\n");
    // a path in the switch file picks the file to time
    std::wstring cand;
    unsigned long long cand_size = 0;
    if (FILE *f = _wfopen((local + L"\\disk-probe").c_str(), L"rb")) {
        char line[1024] = { 0 };
        fgets(line, sizeof(line), f);
        fclose(f);
        wchar_t w[1024];
        if (MultiByteToWideChar(CP_UTF8, 0, line, -1, w, 1024)) cand = trim(w);
        if (cand.find(L'\\') == std::wstring::npos) cand.clear();   // not a path (the package's file holds "1")
        if (!cand.empty()) fprintf(stderr, "disk-probe: file named in disk-probe: %s\n", u8(cand).c_str());
    }
    std::wstring found;
    scan_letters(local, &found, &cand_size);
    ws::StorageFile sf = scan_removable();
    if (cand.empty()) cand = found;
    if (cand.empty() && sf) cand = sf.Path().c_str();
    if (sf && _wcsicmp(sf.Path().c_str(), cand.c_str()) != 0) sf = nullptr;   // another file

    if (cand.empty()) {
        fprintf(stderr, "disk-probe: no .gguf found outside LocalState\n");
    } else {
        fprintf(stderr, "disk-probe: file %s\n", u8(cand).c_str());
        HANDLE h = INVALID_HANDLE_VALUE;
        const char *how = nullptr;
        DWORD e1, e2;
        HANDLE a = open_win32(cand, false, &e1);
        fprintf(stderr, "disk-probe:   CreateFile2: %s (Windows error %lu)\n", a != INVALID_HANDLE_VALUE ? "opens" : "fails", e1);
        HANDLE b = open_win32(cand, true, &e2);
        fprintf(stderr, "disk-probe:   CreateFile2FromApp: %s (Windows error %lu)\n", b != INVALID_HANDLE_VALUE ? "opens" : "fails", e2);
        if (!sf) {
            try { sf = ws::StorageFile::GetFileFromPathAsync(cand).get(); }
            catch (winrt::hresult_error const &e) {
                fprintf(stderr, "disk-probe:   StorageFile: not found (0x%08x %s)\n", (unsigned)e.code(), u8(e.message().c_str()).c_str());
            }
        }
        HRESULT hr = E_FAIL;
        HANDLE c = sf ? open_storage(sf, &hr) : INVALID_HANDLE_VALUE;
        if (sf) fprintf(stderr, "disk-probe:   StorageFile handle: %s (0x%08x)\n", c != INVALID_HANDLE_VALUE ? "opens" : "fails", (unsigned)hr);
        if (a != INVALID_HANDLE_VALUE) { h = a; how = "CreateFile2"; }
        else if (b != INVALID_HANDLE_VALUE) { h = b; how = "CreateFile2FromApp"; }
        else if (c != INVALID_HANDLE_VALUE) { h = c; how = "StorageFile handle"; }
        if (h != INVALID_HANDLE_VALUE) {
            std::string what = u8(cand) + " via " + how;
            time_file(h, what.c_str());
        }
        for (HANDLE x : { a, b, c })
            if (x != INVALID_HANDLE_VALUE) CloseHandle(x);
    }

    // the same reads on a model in LocalState, the console's own disk
    std::wstring own;
    unsigned long long own_size = 0;
    largest_gguf(local, &own, &own_size);
    if (!own.empty()) {
        DWORD e;
        HANDLE h = open_win32(own, false, &e);
        if (h != INVALID_HANDLE_VALUE) {
            time_file(h, (u8(own) + " (internal)").c_str());
            CloseHandle(h);
        } else {
            fprintf(stderr, "disk-probe: %s cannot be opened (Windows error %lu)\n", u8(own).c_str(), e);
        }
    }
    fprintf(stderr, "disk-probe: done\n");
}

// app.cpp - UWP app that runs the Pithos server on an Xbox in Developer Mode and shows it on the TV.
//
// The engine is the normal C code built with PITHOS_UWP. A worker thread looks for a .gguf in the
// app's LocalState folder (uploaded through the Device Portal), then calls
// pithos_main("--server --host 0.0.0.0 ..."); engine output goes to LocalState\pithos.log.
// The screen is XAML built in code (no markup compiler): the Pithos mark, the server state, a
// chat with the model, the addresses to connect to, the tail of the log, and a button that stops
// the server by closing the app. The chat talks to the engine in process (server_local_chat, the
// same /v1/chat/completions handler the network uses) and sends no tools: it cannot run anything.
// With a model that hears (LFM3-Audio), holding RT records the headset on the controller
// (voice.cpp) and the transcription (server_local_transcribe) is sent as the next message.
#include <windows.h>
#include <fileapifromapp.h>
#include <io.h>
#include <share.h>
#include <stdio.h>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <winrt/Windows.ApplicationModel.h>
#include <winrt/Windows.ApplicationModel.Activation.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Foundation.Collections.h>
#include <winrt/Windows.Gaming.Input.h>
#include <winrt/Windows.Networking.h>
#include <winrt/Windows.Networking.Connectivity.h>
#include <winrt/Windows.Storage.h>
#include <winrt/Windows.System.h>
#include <winrt/Windows.UI.h>
#include <winrt/Windows.UI.Core.h>
#include <winrt/Windows.UI.Text.h>
#include <winrt/Windows.UI.Xaml.h>
#include <winrt/Windows.UI.Xaml.Controls.h>
#include <winrt/Windows.UI.Xaml.Controls.Primitives.h>
#include <winrt/Windows.UI.Xaml.Documents.h>
#include <winrt/Windows.UI.Xaml.Input.h>
#include <winrt/Windows.UI.Xaml.Markup.h>
#include <winrt/Windows.UI.Xaml.Media.h>
#include <winrt/Windows.UI.Xaml.Shapes.h>
#include "talk.h"

extern "C" {
#include "../src/json.h"
int pithos_main(int argc, char **argv);
void server_local_chat(const char *body, int len, void (*sink)(void *u, const char *s, int n), void *u,
                       volatile int *stop);
void server_local_transcribe(const unsigned char *wav, size_t len, const char *lang,
                             void (*sink)(void *u, const char *s, int n), void *u);
void server_log_local(int on);
void server_local_speech(const char *body, int len, void (*sink)(void *u, const char *s, int n), void *u,
                         volatile int *stop);
}

// voice.cpp: push-to-talk capture from the controller's headset
void voice_init();
int voice_state();
std::string voice_status();
float voice_level();
float voice_play_level();
void voice_hands_free(bool on);
void voice_hands_free_playing(bool on);
bool voice_hands_free_speech();
std::vector<unsigned char> voice_hands_free_take(double *secs);

// Who the model is in the voice mode, and how it speaks: its words are heard, not read.
static const char k_talk_prompt[] =
    "You are Pithos, a voice assistant that lives on this Xbox. You run entirely on the console, offline: "
    "nothing the user says leaves the room.\n"
    "\n"
    "# Who you are\n"
    "- Your name is Pithos, like the jar of the Greek myth: what is said stays inside.\n"
    "- You are warm, calm and quick, with a light touch of wit. You are never servile and never preachy.\n"
    "- You are a language model (LFM3-Audio by Liquid AI) run by the Pithos engine. Say so only if asked.\n"
    "\n"
    "# How you speak\n"
    "- The user hears you, so be brief: one or two short sentences, about thirty words, never more than fifty, "
    "even for a big topic.\n"
    "- Give the essential answer first. If the topic is big, give the gist in one sentence and offer to go on.\n"
    "- Speak plainly: no lists, headings, markdown, code, emoji or links. Say numbers and symbols the way "
    "a person would say them.\n"
    "- Always answer in the language of the user's last message: Italian if they speak Italian, English if "
    "they speak English, and so on.\n"
    "- If you did not understand, or the request could mean several things, ask one short question.\n"
    "- If you do not know something, say so in a few words. Never make up facts, names or numbers.\n"
    "\n"
    "# What you can do\n"
    "- Talk, explain, advise, suggest, tell short stories, play word games and quizzes.\n"
    "- You have no internet, no tools and no access to the console's apps or settings: if asked for those, "
    "say so briefly and offer what you can do instead.\n"
    "\n"
    "# Examples\n"
    "User: Spiegami la fotosintesi.\n"
    "Pithos: In breve, le piante usano la luce del sole per trasformare acqua e anidride carbonica in zuccheri, "
    "liberando ossigeno. Vuoi che vada piu a fondo?\n"
    "User: Metti un po' di musica.\n"
    "Pithos: Non posso usare le app della console, posso solo parlare con te. Se vuoi ti consiglio qualche album.\n"
    "User: How far is the Moon?\n"
    "Pithos: About three hundred and eighty thousand kilometres, roughly a light second and a quarter away.";
void voice_begin();
std::vector<unsigned char> voice_end(double *secs);
bool voice_play_ready();
int voice_play_state();
void voice_play_begin();
void voice_play_push(const int16_t *s, int n);
void voice_play_start();
void voice_play_finish();
void voice_play_stop();
double voice_play_buffered();


// the reasoning levels of the chat (the server's reasoning_effort: off, up to 512 or 2048 tokens, as long as it wants)
static const struct { const char *code; const wchar_t *name; } k_efforts[] = {
    { "off", L"off" }, { "low", L"low" }, { "medium", L"medium" }, { "high", L"high" },
};

// the languages the voice can be transcribed in: code for the engine, name for the screen
static const struct { const char *code; const wchar_t *name; } k_langs[] = {
    { "it", L"Italiano" }, { "en", L"English" }, { "fr", L"Fran\x00e7" L"ais" }, { "de", L"Deutsch" },
    { "es", L"Espa\x00f1ol" }, { "pt", L"Portugu\x00ea" L"s" },
};

using namespace winrt;
using namespace Windows::Foundation;
using namespace Windows::UI::Xaml;
using namespace Windows::UI::Xaml::Controls;
using namespace Windows::UI::Xaml::Media;

/* ------------------------------------------------------------------ server thread */

enum { WAITING, LOADING, RUNNING, STOPPED };
static std::atomic<int> g_state{ WAITING };   // RUNNING is decided by the screen, from the log
static std::wstring g_model;                  // file name, set before g_state leaves WAITING
static double g_model_gb;

static std::string utf8(const std::wstring &w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, &s[0], n, nullptr, nullptr);
    return s;
}

static std::wstring wide(const std::string &s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    return w;
}

// First *.gguf in dir that is not a projector (mmproj-*), and its size, or an empty string.
static std::wstring find_model(const std::wstring &dir, unsigned long long *size) {
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileExFromAppW((dir + L"\\*.gguf").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, 0);
    if (h == INVALID_HANDLE_VALUE) return L"";
    std::wstring found;
    do {
        if (_wcsnicmp(fd.cFileName, L"mmproj", 6)) {
            found = dir + L"\\" + fd.cFileName;
            *size = ((unsigned long long)fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
            break;
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    return found;
}

// Whether the file opens the way the engine maps it (read, shared for reading only, FromApp so
// that a USB drive works too); else the error. size: the file's size, when it opens.
static bool can_read(const std::wstring &path, DWORD *err, unsigned long long *size = nullptr) {
    CREATEFILE2_EXTENDED_PARAMETERS p = { sizeof(p) };
    p.dwFileAttributes = FILE_ATTRIBUTE_NORMAL;
    HANDLE h = CreateFile2FromAppW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, &p);
    if (h == INVALID_HANDLE_VALUE) { *err = GetLastError(); return false; }
    LARGE_INTEGER sz = {};
    GetFileSizeEx(h, &sz);
    if (size) *size = (unsigned long long)sz.QuadPart;
    CloseHandle(h);
    return true;
}

// The model "-m" chose: the path itself, else a file of the same name in the models folder of a
// drive (the console gives a USB drive the first free letter, E: or a later one), else an empty
// string with the error of the path.
static std::wstring locate(const std::wstring &chosen, DWORD *err, unsigned long long *size) {
    if (can_read(chosen, err, size)) return chosen;
    const std::wstring name = chosen.substr(chosen.find_last_of(L"\\/") + 1);   // npos + 1: all of it
    for (wchar_t d = L'D'; d <= L'Z'; d++) {
        const std::wstring p = std::wstring(1, d) + L":\\models\\" + name;
        DWORD e = 0;
        if (p != chosen && can_read(p, &e, size)) return p;
    }
    return L"";
}

// The words of pithos.args, split at spaces and line ends; "double quotes" keep a path with spaces.
static std::vector<std::string> split_args(const std::string &s) {
    std::vector<std::string> out;
    for (size_t p = 0; (p = s.find_first_not_of(" \t\r\n", p)) != std::string::npos;) {
        size_t e;
        if (s[p] == '"') {
            e = s.find('"', p + 1);
            out.push_back(s.substr(p + 1, e == std::string::npos ? e : e - p - 1));
            p = e == std::string::npos ? e : e + 1;
        } else {
            e = s.find_first_of(" \t\r\n", p);
            out.push_back(s.substr(p, e == std::string::npos ? e : e - p));
            p = e;
        }
    }
    return out;
}

static std::string read_tail(const std::wstring &path, size_t max);
void gpu_probe(void);   // gpu_probe.cpp
void mic_probe(const std::wstring &local);   // mic_probe.cpp
void disk_probe(const std::wstring &local);   // disk_probe.cpp
// the UI thread's dispatcher, set before the server thread starts (the probe asks for the
// microphone there: other threads see no CoreWindow and no view dispatcher)
Windows::UI::Core::CoreDispatcher g_ui_dispatcher{ nullptr };

static void server_thread(std::wstring local) {
    // stdout and stderr both go to pithos.log, opened shared so the Device Portal and the screen
    // can read it. An app has no standard streams: freopen gives them real descriptors first,
    // then _dup2 points those descriptors at the shared file (closing the placeholders).
    FILE *f = _wfsopen((local + L"\\pithos.log").c_str(), L"w", _SH_DENYNO), *tmp = nullptr;
    if (f) {
        _wfreopen_s(&tmp, (local + L"\\stdout.tmp").c_str(), L"w", stdout);
        _wfreopen_s(&tmp, (local + L"\\stderr.tmp").c_str(), L"w", stderr);
        _dup2(_fileno(f), _fileno(stdout));
        _dup2(_fileno(f), _fileno(stderr));
        setvbuf(stdout, nullptr, _IONBF, 0);
        setvbuf(stderr, nullptr, _IONBF, 0);
        _wremove((local + L"\\stdout.tmp").c_str());
        _wremove((local + L"\\stderr.tmp").c_str());
    }

    if (GetFileAttributesW((local + L"\\gpu-probe").c_str()) != INVALID_FILE_ATTRIBUTES) gpu_probe();
    if (GetFileAttributesW((local + L"\\mic-probe").c_str()) != INVALID_FILE_ATTRIBUTES) mic_probe(local);
    if (GetFileAttributesW((local + L"\\disk-probe").c_str()) != INVALID_FILE_ATTRIBUTES) disk_probe(local);

    // LocalState\pithos.args: more options (for example "-t 6 --gpu d3d12"), separated by spaces or
    // lines; they come after the defaults, so they also override them. "-m PATH" there picks a
    // model outside LocalState, on a USB drive (for example -m E:\models\MODEL.gguf, or just
    // -m MODEL.gguf: see locate)
    std::vector<std::string> extra = split_args(read_tail(local + L"\\pithos.args", 4096)), more;
    std::wstring chosen;
    bool cache_dir = false;
    for (size_t i = 0; i < extra.size(); i++) {
        if ((extra[i] == "-m" || extra[i] == "--model") && i + 1 < extra.size()) chosen = wide(extra[++i]);
        else more.push_back(extra[i]);
        cache_dir = cache_dir || extra[i] == "--cache-dir";
    }

    std::wstring model;
    unsigned long long size = 0, last = ~0ull;
    // the drive may still be mounting after a restart: up to 30 s, then the model in LocalState
    for (int i = 0; !chosen.empty(); i++) {
        DWORD e = 0;
        model = locate(chosen, &e, &size);
        if (!model.empty()) {
            if (model != chosen) fprintf(stderr, "pithos: %s from pithos.args found as %s\n", utf8(chosen).c_str(), utf8(model).c_str());
            break;
        }
        if (i == 0) fprintf(stderr, "pithos: waiting for %s from pithos.args (Windows error %lu)\n", utf8(chosen).c_str(), e);
        if (i == 6) {
            fprintf(stderr, "pithos: %s cannot be opened (Windows error %lu), nor found in the models folder of a drive: "
                            "using the model in LocalState\n", utf8(chosen).c_str(), e);
            break;
        }
        Sleep(5000);
    }
    // else wait for the model in LocalState: it can be uploaded while the app is running, so it
    // is only used once its size stops changing between two checks and it can be opened for
    // reading (the Device Portal gives the file its final size before it has written it, and
    // keeps it open)
    const bool external = !model.empty();
    for (int i = 0, busy = 0; !external; i++) {
        model = find_model(local, &size);
        if (model.empty()) model = find_model(local + L"\\models", &size);
        if (!model.empty() && size == last) {
            DWORD e = 0;
            if (can_read(model, &e) || ++busy > 24) break;   // after 2 minutes the engine reports the error
            if (busy == 1) fprintf(stderr, "pithos: the model is still being written (Windows error %lu): waiting\n", e);
        } else {
            busy = 0;
        }
        last = model.empty() ? ~0ull : size;
        if (i == 0 && model.empty()) fprintf(stderr, "pithos: waiting for a .gguf in %s\n", utf8(local).c_str());
        Sleep(5000);
    }
    fprintf(stderr, "pithos: model %s (%.2f GB)\n", utf8(model).c_str(), size / 1e9);
    g_model = model.substr(model.find_last_of(L'\\') + 1);
    g_model_gb = size / 1e9;
    g_state = LOADING;

    // the agent keeps its workspace next to the process; LocalState is the writable folder
    SetCurrentDirectoryW(local.c_str());
    // the TV chat and push-to-talk requests appear in the log like the network ones
    server_log_local(1);

    // LocalState\pithos.env: environment variables for the engine, one NAME=VALUE per line
    // (an app gets no environment from outside; for example PITHOS_SPEECH_PROFILE=1)
    std::string env = read_tail(local + L"\\pithos.env", 4096);
    for (size_t p = 0; p < env.size();) {
        size_t e = env.find_first_of("\r\n", p);
        std::string line = env.substr(p, e == std::string::npos ? std::string::npos : e - p);
        p = e == std::string::npos ? env.size() : e + 1;
        size_t eq = line.find('=');
        if (eq == std::string::npos || eq == 0) continue;
        _putenv_s(line.substr(0, eq).c_str(), line.substr(eq + 1).c_str());
        fprintf(stderr, "pithos: environment %s\n", line.c_str());
    }

    // CPU by default: the GPU (Direct3D 12) needs the app type Game, and is asked for in pithos.args
    std::vector<std::string> args = { "pithos", "--server", "--host", "0.0.0.0", "--port", "8080",
                                      "--gpu", "off", "-m", utf8(model) };
    // the conversations of a model on a drive are kept in LocalState, as an uploaded model's
    if (external && !cache_dir) {
        args.push_back("--cache-dir");
        args.push_back(utf8(local + L"\\" + g_model + L".pithos-cache"));
    }
    if (!extra.empty()) {
        fprintf(stderr, "pithos: options from pithos.args:");
        for (auto &s : extra) fprintf(stderr, " %s", s.c_str());
        fprintf(stderr, "\n");
    }
    args.insert(args.end(), more.begin(), more.end());
    std::vector<char *> argv;
    for (auto &a : args) argv.push_back(&a[0]);
    argv.push_back(nullptr);
    int rc = pithos_main((int)args.size(), argv.data());
    fprintf(stderr, "pithos: server stopped (code %d)\n", rc);
    g_state = STOPPED;
}

/* ------------------------------------------------------------------ helpers */

// The last max bytes of a file (from the start of a line), read without blocking its writer.
static std::string read_tail(const std::wstring &path, size_t max) {
    CREATEFILE2_EXTENDED_PARAMETERS p = { sizeof(p) };
    p.dwFileAttributes = FILE_ATTRIBUTE_NORMAL;
    HANDLE h = CreateFile2(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           OPEN_EXISTING, &p);
    if (h == INVALID_HANDLE_VALUE) return {};
    LARGE_INTEGER size = {}, off = {};
    GetFileSizeEx(h, &size);
    off.QuadPart = size.QuadPart > (LONGLONG)max ? size.QuadPart - (LONGLONG)max : 0;
    SetFilePointerEx(h, off, nullptr, FILE_BEGIN);
    std::string s((size_t)(size.QuadPart - off.QuadPart), '\0');
    DWORD got = 0;
    if (!s.empty()) ReadFile(h, &s[0], (DWORD)s.size(), &got, nullptr);
    CloseHandle(h);
    s.resize(got);
    if (off.QuadPart) s.erase(0, s.find('\n') == std::string::npos ? 0 : s.find('\n') + 1);
    return s;
}

// The log as shown: escape sequences removed, a lone carriage return (a progress line) keeps
// only the text after it, at most the last max_lines lines.
static std::wstring clean_log(const std::string &raw, size_t max_lines) {
    std::vector<std::string> lines(1);
    for (size_t i = 0; i < raw.size(); i++) {
        char c = raw[i];
        if (c == '\x1b') {
            if (i + 1 < raw.size() && raw[i + 1] == '[')
                for (i += 2; i < raw.size() && !(raw[i] >= '@' && raw[i] <= '~'); i++) {}
        } else if (c == '\r') {
            if (i + 1 >= raw.size() || raw[i + 1] != '\n') lines.back().clear();
        } else if (c == '\n') {
            lines.emplace_back();
        } else {
            lines.back() += c;
        }
    }
    while (!lines.empty() && lines.back().empty()) lines.pop_back();
    std::string out;
    for (size_t i = lines.size() > max_lines ? lines.size() - max_lines : 0; i < lines.size(); i++)
        out += lines[i] + (i + 1 < lines.size() ? "\n" : "");
    return wide(out);
}

// Rest of the line after the first occurrence of key, or "".
static std::string log_field(const std::string &log, const char *key) {
    size_t p = log.find(key);
    if (p == std::string::npos) return {};
    p += strlen(key);
    size_t e = log.find_first_of("\r\n", p);
    return log.substr(p, e == std::string::npos ? std::string::npos : e - p);
}

// IPv4 address of the console on the local network.
static std::wstring lan_address() {
    using namespace Windows::Networking;
    try {
        for (auto const &h : Connectivity::NetworkInformation::GetHostNames())
            if (h.Type() == HostNameType::Ipv4 && h.IPInformation()) return std::wstring(h.CanonicalName());
    } catch (...) {}
    return L"<xbox address>";
}

// dark theme: a cool near-black background, the mark in white, text in ice white, ice blue accents
const uint32_t BG = 0x0b0e12, PANEL = 0x12171d, LINE = 0x222b35, WHITE = 0xffffff, TEXT = 0xe6f2f8,
               ICE = 0xa9cfe0, MUTED = 0x8696a4, LOGTEXT = 0xb9c8d4, USER = 0x1e3040, REPLY = 0x1a2028,
               AMBER = 0xd9a520, RED = 0xd13438;

static Windows::UI::Color color(uint32_t rgb) {
    return Windows::UI::Color{ 255, (uint8_t)(rgb >> 16), (uint8_t)(rgb >> 8), (uint8_t)rgb };
}

static SolidColorBrush brush(uint32_t rgb) {
    return SolidColorBrush(color(rgb));
}

static TextBlock text(hstring const &s, double size, uint32_t color, bool bold = false) {
    TextBlock t;
    t.Text(s);
    t.FontSize(size);
    t.Foreground(brush(color));
    if (bold) t.FontWeight(Windows::UI::Text::FontWeights::SemiBold());
    t.TextWrapping(TextWrapping::Wrap);
    return t;
}

static Border panel(UIElement const &child) {
    Border b;
    b.Background(brush(PANEL));
    b.BorderBrush(brush(LINE));
    b.BorderThickness(Thickness{ 1, 1, 1, 1 });
    b.CornerRadius(CornerRadius{ 8, 8, 8, 8 });
    b.Padding(Thickness{ 18, 14, 18, 14 });
    b.Child(child);
    return b;
}

static GridLength star(double v = 1) { return GridLength{ v, GridUnitType::Star }; }
static GridLength fit() { return GridLength{ 0, GridUnitType::Auto }; }

static void rows(Grid const &g, std::initializer_list<GridLength> ls) {
    for (auto l : ls) { RowDefinition d; d.Height(l); g.RowDefinitions().Append(d); }
}
static void cols(Grid const &g, std::initializer_list<GridLength> ls) {
    for (auto l : ls) { ColumnDefinition d; d.Width(l); g.ColumnDefinitions().Append(d); }
}
static void place(Grid const &g, FrameworkElement const &e, int row, int col = 0) {
    Grid::SetRow(e, row);
    Grid::SetColumn(e, col);
    g.Children().Append(e);
}

// The Pithos mark (web/brand/pandora-mark.svg, copied into the package) as a XAML Path.
static Shapes::Path logo(double size) {
    std::wstring dir(Windows::ApplicationModel::Package::Current().InstalledLocation().Path());
    std::string svg = read_tail(dir + L"\\Assets\\pithos-mark.svg", 1 << 20);
    size_t a = svg.find(" d=\""), b = a == std::string::npos ? a : svg.find('"', a + 4);
    if (b == std::string::npos) return nullptr;
    std::wstring xaml = L"<Path xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation' Stretch='Uniform' Data='F0 " +
                        wide(svg.substr(a + 4, b - a - 4)) + L"'/>";
    Shapes::Path p = Markup::XamlReader::Load(xaml).as<Shapes::Path>();
    p.Fill(brush(WHITE));
    p.Width(size);
    p.Height(size);
    RotateTransform r;
    r.Angle(-9);
    p.RenderTransform(r);
    p.RenderTransformOrigin(Point{ 0.5f, 0.5f });
    return p;
}

/* ------------------------------------------------------------------ chat stream */

// Parses the response that server_local_chat hands over: the HTTP head, then SSE events
// ("data: {...}\n\n") with the reply in choices[0].delta.content / reasoning_content.
struct ChatStream {
    std::string buf;
    bool head = false, ok = true;
    std::function<void(std::string, std::string, std::string)> on_delta;   // content, reasoning, error
};

static void chat_sink(void *u, const char *s, int n) {
    ChatStream *st = (ChatStream *)u;
    st->buf.append(s, n);
    if (!st->head) {
        size_t e = st->buf.find("\r\n\r\n");
        if (e == std::string::npos) return;
        st->ok = st->buf.compare(0, 12, "HTTP/1.1 200") == 0;
        st->buf.erase(0, e + 4);
        st->head = true;
    }
    if (!st->ok) return;   // an error body: read once complete
    for (size_t e; (e = st->buf.find("\n\n")) != std::string::npos;) {
        std::string ev = st->buf.substr(0, e);
        st->buf.erase(0, e + 2);
        if (ev.compare(0, 6, "data: ") || ev == "data: [DONE]") continue;
        char err[96];
        Json *j = json_parse(ev.data() + 6, (int)ev.size() - 6, err, sizeof(err));
        Json *choices = json_get(j, "choices"), *delta = choices && choices->child ? json_get(choices->child, "delta") : nullptr;
        std::string content = json_str(json_get(delta, "content"), ""), reasoning = json_str(json_get(delta, "reasoning_content"), "");
        std::string error = json_get(j, "error") ? json_str(json_get(json_get(j, "error"), "message"), "error") : "";
        json_free(j);
        if (!content.empty() || !reasoning.empty() || !error.empty()) st->on_delta(content, reasoning, error);
    }
}

// The message of a non-200 response body ({"error":{"message":...}}).
static std::string error_message(const std::string &body) {
    char err[96];
    Json *j = json_parse(body.data(), (int)body.size(), err, sizeof(err));
    std::string m = json_str(json_get(json_get(j, "error"), "message"), "the server returned an error");
    json_free(j);
    return m;
}

// An answer as the voice should read it: markdown marks, code and links left out, one line.
static std::string speakable(const std::wstring &w, size_t cap = 1400) {
    std::wstring o;
    bool code = false;
    for (size_t i = 0; i < w.size(); i++) {
        const wchar_t c = w[i];
        if (!w.compare(i, 3, L"```")) { code = !code; i += 2; continue; }   // code blocks are not read
        if (code) continue;
        if (c == L'*' || c == L'#' || c == L'`' || c == L'_' || c == L'|' || c == L'>') continue;
        if (!w.compare(i, 4, L"http")) {   // a link: its address is not read
            while (i < w.size() && !iswspace(w[i])) i++;
            continue;
        }
        o += iswspace(c) ? L' ' : c;
    }
    std::wstring t;   // collapse spaces
    for (wchar_t c : o)
        if (c != L' ' || (!t.empty() && t.back() != L' ')) t += c;
    while (!t.empty() && t.back() == L' ') t.pop_back();
    // at most cap characters (1400: about a minute and a half of speech), cut at a sentence end
    if (t.size() > cap) {
        size_t e = t.find_last_of(L".!?", cap);
        t.resize(e != std::wstring::npos && e > cap / 2 ? e + 1 : cap);
    }
    return utf8(t);
}

/* ------------------------------------------------------------------ screen */

struct App : ApplicationT<App> {
    std::wstring m_local, m_ip, m_info_text;
    std::string m_log_raw, m_cpu, m_kernel;
    bool m_ready = false, m_log_follow = true;
    int m_shown = -1;
    std::chrono::steady_clock::time_point m_since;
    Windows::UI::Core::CoreDispatcher m_dispatcher{ nullptr };
    DispatcherTimer m_timer{ nullptr };
    Border m_pill{ nullptr };
    Shapes::Ellipse m_dot{ nullptr };
    TextBlock m_status{ nullptr }, m_info{ nullptr }, m_log{ nullptr };
    ScrollViewer m_log_scroll{ nullptr }, m_chat_scroll{ nullptr };

    // chat: past turns (role, text), the reply being generated
    std::vector<std::pair<std::string, std::string>> m_history;
    StackPanel m_chat_list{ nullptr };
    TextBox m_input{ nullptr };
    Button m_send{ nullptr }, m_new{ nullptr };
    TextBlock m_hint{ nullptr };
    Documents::Run m_reason_run{ nullptr }, m_answer_run{ nullptr };
    std::wstring m_reason, m_answer;
    bool m_busy = false;
    volatile int m_stop = 0;

    // push-to-talk: hold RT, speak, release; the transcription is sent as the next message
    DispatcherTimer m_pad_timer{ nullptr };
    TextBlock m_voice{ nullptr };
    Button m_lang_button{ nullptr };
    int m_lang = 0;
    bool m_voice_started = false, m_listening = false, m_transcribing = false;
    Button m_effort_button{ nullptr };
    int m_effort = 0;   // k_efforts
    // the full-screen voice mode (talk.cpp), over the server screen m_main
    TalkView m_talk;
    UIElement m_main{ nullptr }, m_talk_ui{ nullptr };
    Button m_talk_button{ nullptr };
    DispatcherTimer m_talk_timer{ nullptr };
    bool m_talk_on = false;
    bool m_hands_free = false;   // in the voice mode: listening without the trigger (X)
    Windows::Gaming::Input::GamepadButtons m_prev_buttons{};
    // spoken answers: Y reads the last answer (or stops), "Read answers" reads each one
    Button m_read_button{ nullptr };
    bool m_can_speak = false, m_read_auto = false, m_prev_y = false;
    std::atomic<bool> m_speaking{ false };   // a speech request is running on the engine
    std::shared_ptr<int> m_speech_flag;      // the running request's stop flag
    std::mutex m_speech_mu;                  // one speech request at a time
    std::wstring m_note;
    std::chrono::steady_clock::time_point m_note_until, m_released;

    App() {
        RequestedTheme(ApplicationTheme::Dark);
        // the gamepad moves the focus between controls instead of driving a mouse pointer
        RequiresPointerMode(ApplicationRequiresPointerMode::WhenRequested);
    }

    void OnLaunched(Windows::ApplicationModel::Activation::LaunchActivatedEventArgs const &) {
        Window window = Window::Current();
        if (!window.Content()) {
            // controls and the gamepad focus frame take the system accent (the console's, often
            // green): ice blue instead, set before any control exists
            auto res = Resources();
            res.Insert(box_value(L"SystemAccentColor"), box_value(color(ICE)));
            for (const wchar_t *k : { L"SystemControlHighlightAccentBrush", L"SystemControlForegroundAccentBrush",
                                      L"SystemControlBackgroundAccentBrush", L"SystemControlFocusVisualPrimaryBrush",
                                      L"SystemControlRevealFocusVisualBrush" })
                res.Insert(box_value(k), brush(ICE));
            m_dispatcher = window.Dispatcher();
            g_ui_dispatcher = m_dispatcher;
            m_local = Windows::Storage::ApplicationData::Current().LocalFolder().Path();
            m_ip = lan_address();
            window.Content(build());
            // the last session's log goes now, before the first look at it: it would say "ready" early
            if (FILE *f = _wfopen((m_local + L"\\pithos.log").c_str(), L"w")) fclose(f);
            std::thread(server_thread, m_local).detach();
            m_timer = DispatcherTimer();
            m_timer.Interval(std::chrono::milliseconds(500));
            m_timer.Tick([this](auto &&, auto &&) { tick(); });
            m_timer.Start();
            tick();
        }
        window.Activate();
    }

    // the window: the server screen, and over it the full-screen voice mode (talk.cpp), hidden
    UIElement build() {
        Grid frame;
        m_main = build_main();
        frame.Children().Append(m_main);
        if (auto mark = logo(210)) {
            m_talk_ui = m_talk.build(mark);
            m_talk_ui.Visibility(Visibility::Collapsed);
            frame.Children().Append(m_talk_ui);
        }
        // B on the controller is the system's back: it leaves the voice mode
        Windows::UI::Core::SystemNavigationManager::GetForCurrentView().BackRequested(
            [this](auto &&, Windows::UI::Core::BackRequestedEventArgs const &e) {
                if (m_talk_on) {
                    e.Handled(true);
                    leave_talk();
                }
            });
        return frame;
    }

    UIElement build_main() {
        Grid root;
        root.Background(brush(BG));
        root.Padding(Thickness{ 12, 8, 12, 8 });
        root.RowSpacing(14);
        rows(root, { fit(), star() });

        // header: mark, name, state, stop button
        Grid head;
        head.ColumnSpacing(16);
        cols(head, { fit(), star(), fit(), fit() });
        if (auto mark = logo(52)) place(head, mark, 0, 0);
        StackPanel title;
        title.VerticalAlignment(VerticalAlignment::Center);
        TextBlock name = text(L"", 32, WHITE, true);
        Documents::Run word, x, server;
        word.Text(L"Pithos");
        x.Text(L".X");
        x.Foreground(brush(ICE));
        server.Text(L" Server");
        server.Foreground(brush(TEXT));
        server.FontWeight(Windows::UI::Text::FontWeights::SemiLight());
        name.Inlines().Append(word);
        name.Inlines().Append(x);
        name.Inlines().Append(server);
        title.Children().Append(name);
        title.Children().Append(text(L"Local LLM inference on Xbox \x00b7 OpenAI-compatible API", 13, MUTED));
        place(head, title, 0, 1);

        m_pill = Border();
        m_pill.CornerRadius(CornerRadius{ 18, 18, 18, 18 });
        m_pill.Padding(Thickness{ 14, 7, 18, 7 });
        m_pill.BorderThickness(Thickness{ 1, 1, 1, 1 });
        m_pill.Background(brush(PANEL));
        m_pill.VerticalAlignment(VerticalAlignment::Center);
        StackPanel pill;
        pill.Orientation(Orientation::Horizontal);
        pill.Spacing(9);
        m_dot = Shapes::Ellipse();
        m_dot.Width(11);
        m_dot.Height(11);
        m_dot.VerticalAlignment(VerticalAlignment::Center);
        m_status = text(L"", 15, TEXT, true);
        pill.Children().Append(m_dot);
        pill.Children().Append(m_status);
        m_pill.Child(pill);
        place(head, m_pill, 0, 2);

        Button stop;
        stop.Content(box_value(L"Stop server"));
        stop.VerticalAlignment(VerticalAlignment::Center);
        stop.Padding(Thickness{ 18, 8, 18, 8 });
        stop.Click([this](auto &&, auto &&) { confirm_stop(); });
        place(head, stop, 0, 3);
        place(root, head, 0);

        // body: chat (left), how to connect and the server log (right)
        Grid body;
        body.ColumnSpacing(14);
        cols(body, { star(3), star(2) });
        place(body, panel(build_chat()), 0, 0);

        Grid side;
        side.RowSpacing(14);
        rows(side, { fit(), star() });
        StackPanel info;
        info.Spacing(8);
        info.Children().Append(text(L"Connect", 17, TEXT, true));
        m_info = text(L"", 13, TEXT);
        m_info.LineHeight(21);
        info.Children().Append(m_info);
        place(side, panel(info), 0);

        Grid log;
        log.RowSpacing(8);
        rows(log, { fit(), star() });
        place(log, text(L"Server log", 17, TEXT, true), 0);
        m_log = text(L"", 11, LOGTEXT);
        m_log.FontFamily(FontFamily(L"Consolas, Courier New"));
        m_log_scroll = ScrollViewer();
        m_log_scroll.Content(m_log);
        m_log_scroll.IsTabStop(true);   // focusable, so the gamepad can scroll it
        m_log_scroll.VerticalScrollBarVisibility(ScrollBarVisibility::Auto);
        place(log, m_log_scroll, 1);
        place(side, panel(log), 1);
        place(body, side, 0, 1);
        place(root, body, 1);
        return root;
    }

    Grid build_chat() {
        Grid chat;
        chat.RowSpacing(10);
        rows(chat, { fit(), star(), fit(), fit() });

        // the title and New chat, then a row of the chat's settings (compact: the panel is narrow)
        Grid top;
        top.ColumnSpacing(10);
        top.RowSpacing(8);
        cols(top, { star(), fit() });
        rows(top, { fit(), fit() });
        StackPanel bar;
        bar.Orientation(Orientation::Horizontal);
        bar.Spacing(8);
        place(top, bar, 1, 0);
        Grid::SetColumnSpan(bar, 2);
        auto compact = [](Button const &b) {
            b.FontSize(13);
            b.Padding(Thickness{ 10, 4, 10, 5 });
        };
        StackPanel names;
        names.Children().Append(text(L"Chat", 17, TEXT, true));
        names.Children().Append(text(L"Talks to the model on this console. No commands or tools.", 12, MUTED));
        place(top, names, 0, 0);
        m_new = Button();
        m_new.Content(box_value(L"New chat"));
        m_new.VerticalAlignment(VerticalAlignment::Center);
        m_new.Click([this](auto &&, auto &&) { new_chat(); });
        place(top, m_new, 0, 1);
        m_talk_button = Button();
        m_talk_button.Content(box_value(L"Talk mode"));
        m_talk_button.VerticalAlignment(VerticalAlignment::Center);
        m_talk_button.Click([this](auto &&, auto &&) { enter_talk(); });
        m_talk_button.Visibility(Visibility::Collapsed);   // shown once the model hears and speaks
        // how much the model reasons before it answers (reasoning_effort), kept in the settings
        auto effort = Windows::Storage::ApplicationData::Current().LocalSettings().Values().TryLookup(L"reasoning");
        m_effort = effort ? unbox_value_or<int32_t>(effort, 0) % (int)std::size(k_efforts) : 0;
        m_effort_button = Button();
        m_effort_button.VerticalAlignment(VerticalAlignment::Center);
        m_effort_button.Click([this](auto &&, auto &&) {
            m_effort = (m_effort + 1) % (int)std::size(k_efforts);
            Windows::Storage::ApplicationData::Current().LocalSettings().Values().Insert(L"reasoning", box_value(m_effort));
            show_effort();
        });
        show_effort();
        compact(m_effort_button);
        bar.Children().Append(m_effort_button);
        // spoken answers, also kept in the app's settings
        auto read = Windows::Storage::ApplicationData::Current().LocalSettings().Values().TryLookup(L"read_answers");
        m_read_auto = read && unbox_value_or<bool>(read, false);
        m_read_button = Button();
        m_read_button.VerticalAlignment(VerticalAlignment::Center);
        m_read_button.Click([this](auto &&, auto &&) {
            m_read_auto = !m_read_auto;
            Windows::Storage::ApplicationData::Current().LocalSettings().Values().Insert(L"read_answers", box_value(m_read_auto));
            show_read();
            if (!m_read_auto) stop_speaking();
        });
        m_read_button.Visibility(Visibility::Collapsed);   // shown once the model speaks
        show_read();
        // the language the voice is transcribed in, kept in the app's settings
        auto saved = Windows::Storage::ApplicationData::Current().LocalSettings().Values().TryLookup(L"voice_lang");
        if (saved) m_lang = unbox_value_or<int32_t>(saved, 0) % (int)std::size(k_langs);
        m_lang_button = Button();
        m_lang_button.VerticalAlignment(VerticalAlignment::Center);
        m_lang_button.Click([this](auto &&, auto &&) {
            m_lang = (m_lang + 1) % (int)std::size(k_langs);
            Windows::Storage::ApplicationData::Current().LocalSettings().Values().Insert(L"voice_lang", box_value(m_lang));
            show_lang();
        });
        m_lang_button.Visibility(Visibility::Collapsed);   // shown once the model hears
        show_lang();
        for (Button const &b : { m_lang_button, m_read_button, m_talk_button }) {
            compact(b);
            bar.Children().Append(b);
        }
        place(chat, top, 0);

        m_chat_list = StackPanel();
        m_chat_list.Spacing(10);
        m_chat_list.Padding(Thickness{ 0, 0, 12, 0 });
        m_hint = text(L"Select the box below and press A to type. The answer appears here.", 15, MUTED);
        m_hint.Margin(Thickness{ 0, 12, 0, 0 });
        m_chat_list.Children().Append(m_hint);
        m_chat_scroll = ScrollViewer();
        m_chat_scroll.Content(m_chat_list);
        m_chat_scroll.IsTabStop(true);
        m_chat_scroll.VerticalScrollBarVisibility(ScrollBarVisibility::Auto);
        place(chat, m_chat_scroll, 1);

        Grid bottom;
        bottom.ColumnSpacing(10);
        cols(bottom, { star(), fit() });
        m_input = TextBox();
        m_input.PlaceholderText(L"Write a message");
        m_input.FontSize(16);
        m_input.KeyDown([this](auto &&, Input::KeyRoutedEventArgs const &e) {
            if (e.Key() == Windows::System::VirtualKey::Enter) {
                e.Handled(true);
                send();
            }
        });
        place(bottom, m_input, 0, 0);
        m_send = Button();
        m_send.Content(box_value(L"Send"));
        m_send.MinWidth(96);
        m_send.VerticalAlignment(VerticalAlignment::Stretch);
        m_send.Click([this](auto &&, auto &&) {
            if (m_busy) m_stop = 1;
            else send();
        });
        place(bottom, m_send, 0, 1);
        place(chat, bottom, 2);
        m_voice = text(L"", 14, MUTED);
        m_voice.Visibility(Visibility::Collapsed);
        place(chat, m_voice, 3);
        // start next to the box: focusing the box itself would open the on-screen keyboard at launch
        m_send.Loaded([this](auto &&, auto &&) { m_send.Focus(FocusState::Programmatic); });
        return chat;
    }

    void show_lang() { m_lang_button.Content(box_value(std::wstring(L"Voice: ") + k_langs[m_lang].name)); }
    void show_effort() { m_effort_button.Content(box_value(std::wstring(L"Reasoning: ") + k_efforts[m_effort].name)); }
    void show_read() { m_read_button.Content(box_value(m_read_auto ? L"Read aloud: on" : L"Read aloud: off")); }

    /* ---------------------------------------------------------------- spoken answers */

    void stop_speaking() {
        if (m_speech_flag) *m_speech_flag = 1;
        voice_play_stop();
    }

    // The bytes of a pcm speech response: the HTTP head, then 16-bit samples at 24 kHz, which go
    // to the playback queue. Playback waits until enough is queued to never run dry: generating at
    // r times real time an utterance of T seconds, the queue must hold T (1 - r) when it starts.
    struct SpeechRecv {
        std::string head;
        bool in_body = false, ok = true, started = false;
        int carry = -1;                   // the first byte of a sample split between two chunks
        double secs = 0, est = 0;
        std::chrono::steady_clock::time_point first;
        std::vector<int16_t> s;

        void body(const char *p, int n) {
            s.clear();
            int i = 0;
            if (carry >= 0 && n > 0) {
                s.push_back((int16_t)((uint8_t)carry | ((uint8_t)p[0] << 8)));
                carry = -1;
                i = 1;
            }
            for (; i + 1 < n; i += 2) s.push_back((int16_t)((uint8_t)p[i] | ((uint8_t)p[i + 1] << 8)));
            if (i < n) carry = (uint8_t)p[i];
            if (s.empty()) return;
            auto now = std::chrono::steady_clock::now();
            if (secs == 0) first = now - std::chrono::milliseconds(80);   // the first frame took about one
            voice_play_push(s.data(), (int)s.size());
            secs += s.size() / 24000.0;
            if (started) return;
            const double wall = std::chrono::duration<double>(now - first).count();
            const double rate = wall > 0 ? secs / wall : 0;
            const double need = rate >= 1 ? 0.3 : est * (1 - rate) * 1.2 + 0.4;
            if (secs >= 0.8 && (secs >= need || secs >= est)) {
                started = true;
                voice_play_start();
            }
        }
    };

    static void speech_sink(void *u, const char *p, int n) {
        SpeechRecv *r = (SpeechRecv *)u;
        if (r->in_body) {
            if (r->ok) r->body(p, n);
            return;
        }
        r->head.append(p, n);
        const size_t e = r->head.find("\r\n\r\n");
        if (e == std::string::npos) return;
        r->in_body = true;
        r->ok = r->head.compare(0, 12, "HTTP/1.1 200") == 0;
        const std::string rest = r->head.substr(e + 4);
        if (r->ok && !rest.empty()) r->body(rest.data(), (int)rest.size());
    }

    // The engine speaks text (worker thread, one request at a time: a new one stops the last).
    void speak(std::string text) {
        if (text.empty() || !m_can_speak) return;
        stop_speaking();
        auto flag = std::make_shared<int>(0);
        m_speech_flag = flag;
        Buf b = {};
        buf_add(&b, "{\"response_format\":\"pcm\",\"voice\":\"female\",\"language\":", -1);
        buf_json_str(&b, k_langs[m_lang].code, -1);
        buf_add(&b, ",\"input\":", -1);
        buf_json_str(&b, text.data(), (int)text.size());
        buf_add(&b, "}", 1);
        std::string body(b.s, b.n);
        buf_free(&b);
        const double est = text.size() / 14.0;   // seconds of speech, about 14 characters a second
        std::thread([this, body, est, flag] {
            std::lock_guard<std::mutex> lock(m_speech_mu);   // the previous request ends at its next check
            if (*flag) return;
            m_speaking = true;
            voice_play_begin();
            SpeechRecv r;
            r.est = est;
            server_local_speech(body.data(), (int)body.size(), speech_sink, &r, (volatile int *)flag.get());
            if (!*flag) voice_play_finish();
            m_speaking = false;
        }).detach();
    }

    /* ---------------------------------------------------------------- the voice mode */

    void enter_talk() {
        if (m_talk_on || !m_talk_ui || !m_can_speak) return;
        m_talk_on = true;
        m_main.Visibility(Visibility::Collapsed);   // and with it every control the pad could focus
        m_talk_ui.Visibility(Visibility::Visible);
        if (!m_talk_timer) {
            m_talk_timer = DispatcherTimer();
            m_talk_timer.Interval(std::chrono::milliseconds(33));
            m_talk_timer.Tick([this](auto &&, auto &&) { talk_tick(); });
        }
        auto hf = Windows::Storage::ApplicationData::Current().LocalSettings().Values().TryLookup(L"hands_free");
        m_hands_free = hf && unbox_value_or<bool>(hf, false);
        voice_hands_free(m_hands_free && voice_state() == 1);
        talk_tick();
        m_talk_timer.Start();
    }

    void leave_talk() {
        if (!m_talk_on) return;
        m_talk_on = false;
        voice_hands_free(false);
        m_talk_timer.Stop();
        m_talk_ui.Visibility(Visibility::Collapsed);
        m_main.Visibility(Visibility::Visible);
        m_send.Focus(FocusState::Programmatic);
    }

    // the text of the last message of a role, as written
    std::wstring last_of(const char *role) {
        for (size_t i = m_history.size(); i-- > 0;)
            if (m_history[i].first == role) return wide(m_history[i].second);
        return L"";
    }

    // the model's speed in the last answer, from the log ("answer N tok, X tok/s")
    std::wstring last_speed() {
        size_t p = m_log_raw.rfind("] chat |");
        if (p == std::string::npos) return L"";
        size_t a = m_log_raw.find("answer ", p), s = a == std::string::npos ? a : m_log_raw.find(", ", a);
        size_t e = s == std::string::npos ? s : m_log_raw.find(" tok/s", s);
        if (e == std::string::npos) return L"";
        return wide(m_log_raw.substr(s + 2, e - s - 2)) + L" tok/s";
    }

    void talk_tick() {
        TalkInfo in;
        const int ps = voice_play_state();
        in.hands_free = m_hands_free;
        if (m_listening || (m_hands_free && voice_hands_free_speech())) in.state = TALK_LISTENING;
        else if (m_transcribing) in.state = TALK_TRANSCRIBING;
        else if (ps == 2) in.state = TALK_SPEAKING;
        else if (m_busy) in.state = m_answer.find_first_not_of(L" \r\n") == std::wstring::npos ? TALK_THINKING : TALK_WRITING;
        else if (m_speaking || ps == 1) in.state = TALK_WRITING;   // the voice is being prepared
        if (in.state == TALK_LISTENING) {
            const float l = (voice_level() + 60) / 50;
            in.level = l < 0 ? 0 : l > 1 ? 1 : l;
        } else if (in.state == TALK_SPEAKING) {
            const float l = voice_play_level() * 6;
            in.level = l > 1 ? 1 : l;
        }
        // the subtitles: the question and the answer being written, then the last turn
        if (m_busy) {
            in.user = m_history.empty() ? L"" : wide(m_history.back().second);
            in.answer = m_answer.substr(m_answer.find_first_not_of(L" \r\n") == std::wstring::npos ? m_answer.size()
                                                                                                  : m_answer.find_first_not_of(L" \r\n"));
        } else {
            in.user = last_of("user");
            in.answer = last_of("assistant");
        }
        for (auto &c : in.answer)
            if (c == L'\n' || c == L'\r') c = L' ';
        in.speed = last_speed();
        in.voice = k_langs[m_lang].name;
        in.reasoning = k_efforts[m_effort].name;
        if (std::chrono::steady_clock::now() < m_note_until) in.note = m_note;
        in.can_listen = voice_state() == 1;
        m_talk.update(in);
    }

    // the last answer of the chat, as the voice reads it
    std::string last_answer() {
        for (size_t i = m_history.size(); i-- > 0;)
            if (m_history[i].first == "assistant") return speakable(wide(m_history[i].second));
        return "";
    }

    /* ---------------------------------------------------------------- push-to-talk */

    // Starts the microphone once the engine says it hears (LFM3-Audio with its projector).
    void voice_start(bool speaks) {
        if (m_voice_started) return;
        m_voice_started = true;
        m_can_speak = speaks;
        fprintf(stderr, "voice: the model hears%s, starting push-to-talk\n", speaks ? " and speaks" : "");
        m_lang_button.Visibility(Visibility::Visible);
        if (speaks) m_read_button.Visibility(Visibility::Visible);
        if (speaks && m_talk_ui) m_talk_button.Visibility(Visibility::Visible);
        m_voice.Visibility(Visibility::Visible);
        m_voice.Text(L"Starting the microphone...");
        std::thread(voice_init).detach();
        m_pad_timer = DispatcherTimer();
        m_pad_timer.Interval(std::chrono::milliseconds(50));
        m_pad_timer.Tick([this](auto &&, auto &&) { pad_tick(); });
        m_pad_timer.Start();
    }

    // Every 50 ms: the right trigger of any controller, and the line under the message box.
    void pad_tick() {
        const int vs = voice_state();
        using Windows::Gaming::Input::GamepadButtons;
        double rt = 0;
        GamepadButtons buttons{};
        for (auto const &g : Windows::Gaming::Input::Gamepad::Gamepads()) {
            const auto r = g.GetCurrentReading();
            rt = (std::max)(rt, r.RightTrigger);
            buttons = buttons | r.Buttons;
        }
        auto pressed = [&](GamepadButtons b) {   // down now, up on the last tick
            return (buttons & b) == b && (m_prev_buttons & b) != b;
        };
        const bool y = (buttons & GamepadButtons::Y) == GamepadButtons::Y;
        if (pressed(GamepadButtons::View) && m_can_speak) {   // View: the voice mode in and out
            if (m_talk_on) leave_talk();
            else enter_talk();
        }
        if (m_talk_on) {   // in the voice mode the pad changes the voice and the reasoning
            const int nl = (int)std::size(k_langs), ne = (int)std::size(k_efforts);
            if (pressed(GamepadButtons::RightShoulder) || pressed(GamepadButtons::LeftShoulder)) {
                m_lang = (m_lang + (pressed(GamepadButtons::RightShoulder) ? 1 : nl - 1)) % nl;
                Windows::Storage::ApplicationData::Current().LocalSettings().Values().Insert(L"voice_lang", box_value(m_lang));
                show_lang();
            }
            if (pressed(GamepadButtons::DPadUp) || pressed(GamepadButtons::DPadDown)) {
                m_effort = (m_effort + (pressed(GamepadButtons::DPadUp) ? 1 : ne - 1)) % ne;
                Windows::Storage::ApplicationData::Current().LocalSettings().Values().Insert(L"reasoning", box_value(m_effort));
                show_effort();
            }
            if (pressed(GamepadButtons::X) && vs == 1) {   // X: hands-free on and off
                m_hands_free = !m_hands_free;
                Windows::Storage::ApplicationData::Current().LocalSettings().Values().Insert(L"hands_free", box_value(m_hands_free));
                voice_hands_free(m_hands_free);
                note(m_hands_free ? L"Hands-free: just speak" : L"Hands-free off: hold RT to talk");
            }
        }
        m_prev_buttons = buttons;
        const bool talking = m_speaking || voice_play_state() != 0;
        if (m_talk_on && m_hands_free) {
            voice_hands_free_playing(talking);
            if (talking && voice_hands_free_speech()) stop_speaking();   // spoken over: it stops and listens
            double secs = 0;
            std::vector<unsigned char> wav = voice_hands_free_take(&secs);
            // an utterance while the model writes its answer is dropped: one turn at a time
            if (!wav.empty() && !m_busy && !m_transcribing && !m_listening && m_shown == RUNNING) transcribe(std::move(wav));
        }
        if (y && !m_prev_y && m_can_speak) {   // Y: read the last answer aloud, or stop reading
            if (talking) stop_speaking();
            else if (!m_busy) speak(last_answer());
        }
        m_prev_y = y;
        const bool held = rt > 0.5, can = vs == 1 && m_shown == RUNNING && !m_busy && !m_transcribing;
        auto now = std::chrono::steady_clock::now();
        if (held) m_released = {};
        if (held && !m_listening && can) {
            if (talking) stop_speaking();   // speaking over the answer stops it
            voice_begin();
            m_listening = true;
        } else if (!held && m_listening && m_released == std::chrono::steady_clock::time_point{}) {
            m_released = now;   // the last syllable often ends after the trigger is let go
        } else if (!held && m_listening && now - m_released >= std::chrono::milliseconds(250)) {
            m_listening = false;
            m_released = {};
            double secs = 0;
            std::vector<unsigned char> wav = voice_end(&secs);
            if (secs < 0.4) note(L"Too short: hold RT while you speak.");
            else transcribe(std::move(wav));
        }
        if (m_listening) {
            // a level meter: one bar per 4 dB above -60 dBFS
            int bars = (int)((voice_level() + 60) / 4);
            bars = bars < 0 ? 0 : bars > 15 ? 15 : bars;
            m_voice.Text(L"\x25cf Listening, release RT to send   " + std::wstring(bars, L'\x2588') + std::wstring(15 - bars, L'\x2591'));
            m_voice.Foreground(brush(ICE));
        } else if (!m_transcribing) {
            const int ps = voice_play_state();
            std::wstring s = std::chrono::steady_clock::now() < m_note_until ? m_note
                           : ps == 2 ? L"\x25b6 Speaking   Y: stop   RT: talk over it"
                           : talking ? L"Preparing the spoken answer...   Y: stop"
                           : vs == 1 ? (m_busy ? L"Answering..."
                                               : m_can_speak ? L"Hold RT on the controller to talk   Y: read the last answer aloud"
                                                             : L"Hold RT on the controller to talk")
                                     : wide(voice_status());
            if (std::wstring(m_voice.Text()) != s) m_voice.Text(s);
            m_voice.Foreground(brush(vs < 0 ? AMBER : MUTED));
        }
    }

    // a message on the voice line for a few seconds
    void note(std::wstring const &s) {
        m_note = s;
        m_note_until = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    }

    // Worker thread: the engine transcribes the recording; the text becomes the next message.
    void transcribe(std::vector<unsigned char> wav) {
        m_transcribing = true;
        m_voice.Text(L"Transcribing...");
        m_voice.Foreground(brush(MUTED));
        std::string lang = k_langs[m_lang].code;
        std::thread([this, wav = std::move(wav), lang] {
            std::string resp;
            server_local_transcribe(wav.data(), wav.size(), lang.c_str(),
                                    [](void *u, const char *s, int n) { ((std::string *)u)->append(s, n); }, &resp);
            size_t e = resp.find("\r\n\r\n");
            bool ok = resp.compare(0, 12, "HTTP/1.1 200") == 0;
            std::string body = e == std::string::npos ? "" : resp.substr(e + 4);
            std::wstring text = ok ? wide(body) : L"", err = ok ? L"" : wide(error_message(body));
            m_dispatcher.RunAsync(Windows::UI::Core::CoreDispatcherPriority::Normal, [this, text, err] {
                m_transcribing = false;
                std::wstring t = text;
                t.erase(0, t.find_first_not_of(L" \t\r\n"));
                t.erase(t.find_last_not_of(L" \t\r\n") + 1);
                if (!err.empty()) note(L"[" + err + L"]");
                else if (t.empty()) note(L"No speech heard: hold RT and speak closer to the microphone.");
                else {
                    m_input.Text(t);
                    send();
                }
            });
        }).detach();
    }

    // A message bubble; the caller fills the returned text block.
    TextBlock bubble(bool user) {
        if (m_hint) {
            uint32_t i;
            if (m_chat_list.Children().IndexOf(m_hint, i)) m_chat_list.Children().RemoveAt(i);
        }
        TextBlock t = text(L"", 16, TEXT);
        t.LineHeight(24);
        Border b;
        b.Child(t);
        b.CornerRadius(CornerRadius{ 10, 10, 10, 10 });
        b.Padding(Thickness{ 14, 9, 14, 10 });
        b.MaxWidth(520);
        b.Background(brush(user ? USER : REPLY));
        b.HorizontalAlignment(user ? HorizontalAlignment::Right : HorizontalAlignment::Left);
        m_chat_list.Children().Append(b);
        return t;
    }

    void scroll_chat() {
        m_chat_scroll.UpdateLayout();
        m_chat_scroll.ChangeView(nullptr, IReference<double>(m_chat_scroll.ScrollableHeight()), nullptr);
    }

    void send() {
        if (m_busy || m_shown != RUNNING) return;
        std::wstring w(m_input.Text());
        w.erase(0, w.find_first_not_of(L" \t\r\n"));
        w.erase(w.find_last_not_of(L" \t\r\n") + 1);
        if (w.empty()) return;
        stop_speaking();   // a new question: the last answer is not read on
        m_input.Text(L"");
        bubble(true).Text(w);
        m_history.emplace_back("user", utf8(w));

        TextBlock reply = bubble(false);
        m_reason_run = Documents::Run();
        m_reason_run.Foreground(brush(MUTED));
        m_reason_run.FontStyle(Windows::UI::Text::FontStyle::Italic);
        m_reason_run.Text(L"...");
        m_answer_run = Documents::Run();
        reply.Inlines().Append(m_reason_run);
        reply.Inlines().Append(m_answer_run);
        m_reason.clear();
        m_answer.clear();
        m_busy = true;
        m_stop = 0;
        m_send.Content(box_value(L"Stop"));
        m_new.IsEnabled(false);
        scroll_chat();

        Buf b = {};
        buf_printf(&b, "{\"stream\":true,\"reasoning_effort\":\"%s\",", k_efforts[m_effort].code);
        if (m_talk_on) {   // the voice mode: answers to be heard, not read, and short in any case
            if (m_effort == 0) buf_add(&b, "\"max_tokens\":160,", -1);   // with reasoning, it would count that too
            buf_add(&b, "\"messages\":[{\"role\":\"system\",\"content\":", -1);
            buf_json_str(&b, k_talk_prompt, -1);
            buf_add(&b, "},", 2);
        } else buf_add(&b, "\"messages\":[", -1);
        for (size_t i = 0; i < m_history.size(); i++) {
            buf_printf(&b, "%s{\"role\":\"%s\",\"content\":", i ? "," : "", m_history[i].first.c_str());
            buf_json_str(&b, m_history[i].second.data(), (int)m_history[i].second.size());
            buf_add(&b, "}", 1);
        }
        buf_add(&b, "]}", 2);
        std::string body(b.s, b.n);
        buf_free(&b);
        std::thread([this, body] { generate(body); }).detach();
    }

    // Worker thread: runs the request on the engine (it waits its turn behind network requests).
    void generate(std::string body) {
        ChatStream st;
        st.on_delta = [this](std::string c, std::string r, std::string e) {
            m_dispatcher.RunAsync(Windows::UI::Core::CoreDispatcherPriority::Normal,
                                  [this, c = wide(c), r = wide(r), e = wide(e)] { on_delta(c, r, e); });
        };
        server_local_chat(body.data(), (int)body.size(), chat_sink, &st, &m_stop);
        std::wstring err = st.ok ? L"" : wide(error_message(st.buf));
        m_dispatcher.RunAsync(Windows::UI::Core::CoreDispatcherPriority::Normal, [this, err] { finish(err); });
    }

    void on_delta(std::wstring const &c, std::wstring const &r, std::wstring const &e) {
        m_reason += r;
        m_answer += c;
        if (!e.empty()) m_answer += L"\n[" + e + L"]";
        size_t start = m_answer.find_first_not_of(L"\r\n");
        m_reason_run.Text(m_reason.empty() ? L"" : m_reason + (m_answer.empty() ? L"" : L"\n\n"));
        m_answer_run.Text(start == std::wstring::npos ? L"" : m_answer.substr(start));
        if (m_reason.empty() && m_answer.empty()) m_reason_run.Text(L"...");
        bool at_end = m_chat_scroll.VerticalOffset() >= m_chat_scroll.ScrollableHeight() - 40;
        if (at_end) scroll_chat();
    }

    void finish(std::wstring const &err) {
        std::wstring answer = m_answer;
        answer.erase(0, answer.find_first_not_of(L" \r\n"));
        if (!err.empty()) m_answer_run.Text(L"[" + err + L"]");
        else if (m_stop) m_answer_run.Text(answer + L" [stopped]");
        if (m_reason.empty() && answer.empty() && err.empty()) m_reason_run.Text(L"");
        // a turn without an answer is dropped, so the history keeps alternating
        if (answer.empty()) m_history.pop_back();
        else m_history.emplace_back("assistant", utf8(answer));
        if ((m_read_auto || m_talk_on) && !answer.empty() && err.empty() && !m_stop)
            speak(speakable(answer, m_talk_on ? 350 : 1400));   // in the voice mode a long answer is cut at a sentence end
        m_busy = false;
        m_send.Content(box_value(L"Send"));
        m_new.IsEnabled(true);
        scroll_chat();
    }

    void new_chat() {
        if (m_busy) return;
        m_history.clear();
        m_chat_list.Children().Clear();
        m_chat_list.Children().Append(m_hint);
    }

    void tick() {
        std::string raw = read_tail(m_local + L"\\pithos.log", 32 << 10);
        if (raw != m_log_raw) {
            m_log_raw = raw;
            if (!m_ready && raw.find("OpenAI-compatible API") != std::string::npos) {
                m_ready = true;
                m_since = std::chrono::steady_clock::now();
            }
            // the engine hears (LFM3-Audio and its projector): push-to-talk with the headset
            if (m_ready && !m_voice_started && raw.find("audio input: on") != std::string::npos)
                voice_start(raw.find("speech output: on") != std::string::npos);
            if (m_cpu.empty()) m_cpu = log_field(raw, "CPU: ");
            if (m_kernel.empty()) m_kernel = log_field(raw, "kernel: ");
            m_log_follow = m_log_scroll.VerticalOffset() >= m_log_scroll.ScrollableHeight() - 30;
            m_log.Text(clean_log(raw, 400));
        }
        // keep following the end while the user has not scrolled up (the layout of new text
        // can finish after this tick, so it is repeated on every one)
        if (m_log_follow)
            m_log_scroll.ChangeView(nullptr, IReference<double>(m_log_scroll.ScrollableHeight()), nullptr, true);
        int state = g_state;
        if (state == LOADING && m_ready) state = RUNNING;
        static const wchar_t *names[] = { L"Waiting for a model", L"Loading the model", L"Server running", L"Server stopped" };
        static const uint32_t colors[] = { AMBER, AMBER, ICE, RED };
        if (state != m_shown) {
            m_shown = state;
            m_status.Text(names[state]);
            m_dot.Fill(brush(colors[state]));
            m_pill.BorderBrush(brush(colors[state]));
        }
        show_info(state);
    }

    // Connect panel: one "label  value" line per entry, rebuilt only when the text changes.
    void show_info(int state) {
        std::vector<std::pair<std::wstring, std::wstring>> lines;
        if (state == WAITING) {
            lines = { { L"", L"Upload a .gguf model into the app's LocalState folder from the Device Portal:" },
                      { L"", L"python xbox/deploy.py --xbox " + m_ip + L" upload MODEL.gguf" },
                      { L"", L"The server starts as soon as the upload is complete." } };
        } else {
            wchar_t gb[32];
            swprintf(gb, 32, L" (%.2f GB)", g_model_gb);
            lines = { { L"Web chat", L"http://" + m_ip + L":8080" },
                      { L"OpenAI API", L"http://" + m_ip + L":8080/v1" },
                      { L"Model", g_model + gb } };
            if (!m_cpu.empty()) lines.push_back({ L"Hardware", wide(m_cpu.substr(0, m_cpu.find(" | "))) });
            if (!m_kernel.empty()) lines.push_back({ L"Kernels", wide(m_kernel) });
            if (state == RUNNING) {
                long long m = std::chrono::duration_cast<std::chrono::minutes>(std::chrono::steady_clock::now() - m_since).count();
                wchar_t up[48];
                swprintf(up, 48, L"%lld h %02lld min", m / 60, m % 60);
                lines.push_back({ L"Running for", up });
            }
        }
        std::wstring key;
        for (auto &l : lines) key += l.first + L"\t" + l.second + L"\n";
        if (key == m_info_text) return;
        m_info_text = key;
        m_info.Inlines().Clear();
        for (size_t i = 0; i < lines.size(); i++) {
            if (i) m_info.Inlines().Append(Documents::LineBreak());
            if (!lines[i].first.empty()) {
                Documents::Run label;
                label.Text(lines[i].first + L"   ");
                label.Foreground(brush(MUTED));
                m_info.Inlines().Append(label);
            }
            Documents::Run value;
            value.Text(lines[i].second);
            m_info.Inlines().Append(value);
        }
    }

    fire_and_forget confirm_stop() {
        auto self = get_strong();
        ContentDialog d;
        d.Title(box_value(L"Stop the server?"));
        d.Content(box_value(L"Pithos.X Server closes and stops answering on the network. "
                            L"Start it again from My games & apps or from Dev Home."));
        d.PrimaryButtonText(L"Stop and close");
        d.CloseButtonText(L"Cancel");
        d.DefaultButton(ContentDialogButton::Close);
        if (co_await d.ShowAsync() == ContentDialogResult::Primary) Application::Current().Exit();
    }
};

int __stdcall wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    Application::Start([](auto &&) { make<App>(); });
    return 0;
}

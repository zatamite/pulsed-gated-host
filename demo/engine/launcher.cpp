// launcher.cpp — Frameless native Windows launcher for 'Window Into the Mind'
// Starts fly_brain_engine.exe hidden, opens Edge App Mode window, and cleanly
// shuts down the engine when the user closes the app window.

#define _CRT_SECURE_NO_WARNINGS
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>
#include <string>

static std::string exe_dir() {
    char buf[MAX_PATH];
    GetModuleFileNameA(nullptr, buf, MAX_PATH);
    std::string s(buf);
    auto p = s.find_last_of("\\/");
    return (p == std::string::npos) ? "." : s.substr(0, p);
}

static bool file_exists(const std::string& path) {
    DWORD attr = GetFileAttributesA(path.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

int WINAPI WinMain(HINSTANCE, HINSTANCE, LPSTR, int) {
    std::string dir = exe_dir();
    std::string engine = dir + "\\fly_brain_engine.exe";
    if (!file_exists(engine)) {
        MessageBoxA(nullptr, "Could not find fly_brain_engine.exe next to WindowIntoTheMind.exe.",
                    "Window Into the Mind", MB_ICONERROR);
        return 1;
    }

    // Start native C++17 whole-brain engine hidden (zero black terminal window)
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::string cmd = "\"" + engine + "\" --connectome \"" + dir + "\\assets\\v783_connectome.bin\" "
                      "--web \"" + dir + "\\web\" --assets \"" + dir + "\\assets\" --port 8769";
    if (!CreateProcessA(nullptr, &cmd[0], nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                        nullptr, dir.c_str(), &si, &pi)) {
        MessageBoxA(nullptr, "Failed to start fly_brain_engine.exe.", "Window Into the Mind", MB_ICONERROR);
        return 1;
    }

    Sleep(650);

    // Prefer Microsoft Edge frameless App Mode window
    const char* edge_paths[] = {
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
    };
    std::string edge;
    for (const char* p : edge_paths) {
        if (file_exists(p)) { edge = p; break; }
    }

    if (!edge.empty()) {
        std::string url_arg = "\"" + edge + "\" --app=http://127.0.0.1:8769 --window-size=1480,900 --no-first-run";
        STARTUPINFOA bsi{};
        bsi.cb = sizeof(bsi);
        PROCESS_INFORMATION bpi{};
        if (CreateProcessA(nullptr, &url_arg[0], nullptr, nullptr, FALSE, 0, nullptr, nullptr, &bsi, &bpi)) {
            WaitForSingleObject(bpi.hProcess, INFINITE);
            CloseHandle(bpi.hProcess);
            CloseHandle(bpi.hThread);
        } else {
            ShellExecuteA(nullptr, "open", "http://127.0.0.1:8769", nullptr, nullptr, SW_SHOWNORMAL);
            WaitForSingleObject(pi.hProcess, INFINITE);
        }
    } else {
        ShellExecuteA(nullptr, "open", "http://127.0.0.1:8769", nullptr, nullptr, SW_SHOWNORMAL);
        MessageBoxA(nullptr, "Window Into the Mind is running in your browser.\nClick OK when finished to stop the brain engine.",
                    "Window Into the Mind", MB_ICONINFORMATION);
    }

    TerminateProcess(pi.hProcess, 0);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return 0;
}

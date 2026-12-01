@echo off
chcp 936 >/dev/null
if not exist "G:\devTools\AutoHotkey\AutoHotkey64.exe" (
    echo 未找到 AutoHotkey：G:\devTools\AutoHotkey\AutoHotkey64.exe
    pause
    exit /b 1
)
start "" "G:\devTools\AutoHotkey\AutoHotkey64.exe" "%~dp0PS校对按键.ahk"
exit /b 0

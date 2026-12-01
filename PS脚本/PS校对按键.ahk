#Requires AutoHotkey v2.0
#SingleInstance Force

; 校对时左手一把按完（Alt + 键盘左下角 Z/X/C/V 一排）：
;   Alt+Z = \     蒙版红色叠加
;   Alt+X = x     交换前景/背景色（画笔黑白）
;   Alt+C = F2    下一张（PS 动作仍绑在 F2）
;   Alt+V = F3    切换原图/蒙版（PS 动作仍绑在 F3）
; 加 Alt 是为了不抢 PS 的缩放(Z)/裁剪(C)/移动(V)工具键，
; 也不会在图层改名、拼音输入时误触发。只在 Photoshop 窗口里生效。

ParentPID := 0
if (A_Args.Length >= 1 && RegExMatch(A_Args[1], "^\d+$"))
    ParentPID := Integer(A_Args[1])

if (ParentPID) {
    ; 由 web.py 带起来时盯着父进程：项目一退出（哪怕是被强杀）自己也退出
    SetTimer CheckParent, 2000
    CheckParent()
}

CheckParent() {
    global ParentPID
    if !ProcessExist(ParentPID)
        ExitApp
}

#HotIf WinActive("ahk_exe Photoshop.exe")
!z::Send "{Raw}\"
!x::Send "{Raw}x"
!c::Send "{F2}"
!v::Send "{F3}"
#HotIf

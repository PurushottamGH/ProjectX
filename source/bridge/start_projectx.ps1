param(
    [string]$Root = 'Desktop\ProjectX_VoiceTest',
    [string]$Url = 'http://127.0.0.1:8765',
    [string]$MindDir = 'Documents\ProjectX_Bridge\.scratch\native_mind',
    [string]$BrainDir = 'Documents\ProjectX_Bridge\.scratch\kernel\brain',
    [switch]$NoVoice,
    [switch]$TraceVoice,
    [string]$Once = '',
    [switch]$Tray,
    [switch]$ForegroundTray,
    [string]$Hotkey = 'Ctrl+Alt+Space',
    [double]$VoiceIdleSeconds = 180.0,
    [switch]$AllowClipboard,
    [double]$SmokeExitAfter = 0.0
)

$priorThreads = $env:OPENBLAS_NUM_THREADS
$launchExit = 0
try {
    $env:OPENBLAS_NUM_THREADS = '1'
    if ($Tray) {
        $trayArgs = @(
            '-B', '-m', 'xaip_bridge.hud_app',
            '--root', $Root,
            '--url', $Url,
            '--mind-dir', $MindDir,
            '--brain-dir', $BrainDir,
            '--watch', 'ProjectX=Documents\ProjectX:ro',
            '--watch', 'ProjectX_Bridge=Documents\ProjectX_Bridge:dev',
            '--hotkey', $Hotkey,
            '--voice-idle-seconds', ([string]$VoiceIdleSeconds)
        )
        if (-not $NoVoice) { $trayArgs += @('--voice', '--speak') }
        if ($AllowClipboard) { $trayArgs += @('--allow-clipboard') }
        if ($ForegroundTray) { $trayArgs += @('--foreground') }
        if ($SmokeExitAfter -gt 0) { $trayArgs += @('--smoke-exit-after', ([string]$SmokeExitAfter)) }

        if ($ForegroundTray -or ($SmokeExitAfter -gt 0)) {
            & 'python.exe' @trayArgs
            $launchExit = $LASTEXITCODE
        } else {
            $quotedArgs = $trayArgs | ForEach-Object {
                if ($_ -match '\s') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
            }
            Start-Process -FilePath 'pythonw.exe' `
                -ArgumentList $quotedArgs `
                -WorkingDirectory 'Documents\ProjectX_Bridge' `
                -WindowStyle Hidden
            $launchExit = 0
        }
    } else {
        $cliArgs = @(
            '-B', '-m', 'xaip_bridge.launcher',
            '--root', $Root,
            '--url', $Url,
            '--mind-dir', $MindDir,
            '--brain-dir', $BrainDir,
            '--watch', 'ProjectX=Documents\ProjectX:ro',
            '--watch', 'ProjectX_Bridge=Documents\ProjectX_Bridge:dev'
        )
        if (-not $NoVoice) { $cliArgs += @('--voice', '--speak') }
        if ($TraceVoice) { $cliArgs += @('--trace-voice') }
        if ($Once) { $cliArgs += @('--once', $Once) }
        if ($PSBoundParameters.ContainsKey('VoiceIdleSeconds')) {
            $cliArgs += @('--voice-idle-seconds', ([string]$VoiceIdleSeconds))
        }

        if ($MyInvocation.ExpectingInput) {
            $input | & 'python.exe' @cliArgs
        } else {
            & 'python.exe' @cliArgs
        }
        $launchExit = $LASTEXITCODE
    }
} finally {
    $env:OPENBLAS_NUM_THREADS = $priorThreads
}
exit $launchExit

<#
.SYNOPSIS
    Install, update or remove TDMS Viewer for the current Windows user.

.DESCRIPTION
    No administrator rights are needed. The script:
      1. Finds Python 3.10 or later (py launcher or python.exe).
      2. Makes a virtual environment in %LOCALAPPDATA%\TDMSViewer\venv and
         installs the viewer from this folder (PySide6, h5py for HDF5 output).
      3. Adds a Start menu entry "TDMS Viewer", adds the viewer to "Open with"
         for .tdms files (default program if .tdms has none yet), and the
         command "tdmsviewer" (in new terminals).
    After new code (git pull), run it again: it updates the installed copy.
    Help > About and "tdmsviewer --version" show the version and build.

.PARAMETER Link
    The installed viewer runs the code of this folder: "git pull" is enough.

.PARAMETER Uninstall
    Remove the installed viewer, the Start menu entry, the .tdms entries and
    the command.

.PARAMETER NoPath
    Do not add the "tdmsviewer" command to the user PATH.

.PARAMETER Python
    Python to use: a path to python.exe, or a command such as "py -3.12".

.PARAMETER InstallDir
    Folder of the installed viewer (default: %LOCALAPPDATA%\TDMSViewer). Give the same
    folder to -Uninstall.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File packaging\install-windows.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File packaging\install-windows.ps1 -Uninstall
#>
[CmdletBinding()]
param(
    [switch]$Link,
    [switch]$Uninstall,
    [switch]$NoPath,
    [string]$Python = "",
    [string]$InstallDir = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version 2.0

$Src = Split-Path -Parent $PSScriptRoot  # the TDMSViewer folder (this script is in packaging\)
if ($InstallDir) { $Root = [IO.Path]::GetFullPath($InstallDir) } else { $Root = Join-Path $env:LOCALAPPDATA "TDMSViewer" }
$Venv = Join-Path $Root "venv"
$Bin = Join-Path $Root "bin"
$VenvPython = Join-Path $Venv "Scripts\python.exe"
$GuiExe = Join-Path $Venv "Scripts\tdmsviewer-gui.exe"  # no console window
$CliExe = Join-Path $Venv "Scripts\tdmsviewer.exe"
$Ico = Join-Path $Root "tdmsviewer.ico"
$Shortcut = Join-Path ([Environment]::GetFolderPath("Programs")) "TDMS Viewer.lnk"
$ProgId = "TDMSViewer.tdms"
$AppKey = "Applications\tdmsviewer-gui.exe"

# -- helpers ----------------------------------------------------------------------

function Invoke-Checked {
    # Run a program; stop with a clear message if its exit code is not 0. Warnings on stderr
    # are not errors (Windows PowerShell 5.1 turns them into errors when the output is redirected).
    param([string]$What, [string]$Exe, [string[]]$Arguments)
    $ErrorActionPreference = "Continue"
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)." }
}

function Test-Python {
    # True if the command runs Python 3.10 or later.
    param([string[]]$Command)
    $ErrorActionPreference = "Continue"  # a missing version writes to stderr: not an error here
    try {
        $rest = @($Command | Select-Object -Skip 1)
        $out = & $Command[0] @rest -c "import sys; print(sys.version_info >= (3, 10))" 2>$null
        return ($LASTEXITCODE -eq 0 -and "$out".Trim() -eq "True")
    } catch {
        return $false
    }
}

function Get-PythonCommand {
    # The Python to install with, as @(program, arguments...).
    if ($Python) {
        if (Test-Path -LiteralPath $Python) { $cmd = @($Python) } else { $cmd = @($Python -split "\s+") }
        if (-not (Test-Python $cmd)) { throw "$Python is not Python 3.10 or later." }
        return ,$cmd
    }
    $tries = @()
    if (Get-Command py -ErrorAction SilentlyContinue) {
        # Newest version first that has wheels for all packages, then any Python 3.
        foreach ($v in "3.14", "3.13", "3.12", "3.11", "3.10") { $tries += ,@("py", "-$v") }
        $tries += ,@("py", "-3")
    }
    if (Get-Command python -ErrorAction SilentlyContinue) { $tries += ,@("python") }
    foreach ($cmd in $tries) {
        if (Test-Python $cmd) { return ,$cmd }
    }
    throw ("Python 3.10 or later is not installed. Install it from https://www.python.org/downloads/ " +
           "(or: winget install -e --id Python.Python.3.13), then run this script again.")
}

function Get-TdmsDefault {
    # Program that opens .tdms files now ("" = none): the user's choice in Explorer, else the
    # default of the user or of the machine. Read before this script changes anything.
    $paths = @("Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts\.tdms\UserChoice|ProgId|HKCU",
               "Software\Classes\.tdms||HKCU", "Software\Classes\.tdms||HKLM")
    foreach ($p in $paths) {
        $sub, $name, $hive = $p -split "\|"
        $base = if ($hive -eq "HKCU") { [Microsoft.Win32.Registry]::CurrentUser } else { [Microsoft.Win32.Registry]::LocalMachine }
        $key = $base.OpenSubKey($sub)
        if ($null -eq $key) { continue }
        $value = ""
        try { $value = [string]$key.GetValue($name) } finally { $key.Close() }
        if ($value) { return $value }
    }
    return ""
}

function Set-ClassValue {
    # HKCU\Software\Classes\<SubKey>: set a string value ("" = default value).
    param([string]$SubKey, [string]$Name, [string]$Value)
    $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey("Software\Classes\$SubKey")
    try { $key.SetValue($Name, $Value, [Microsoft.Win32.RegistryValueKind]::String) } finally { $key.Close() }
}

function Get-UserPath {
    # User PATH as stored (REG_EXPAND_SZ: %VARIABLES% stay unexpanded).
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey("Environment")
    if ($null -eq $key) { return "" }
    try {
        return [string]$key.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
    } finally { $key.Close() }
}

function Set-UserPath {
    param([string]$Value)
    $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey("Environment")
    try { $key.SetValue("Path", $Value, [Microsoft.Win32.RegistryValueKind]::ExpandString) } finally { $key.Close() }
}

function Send-Notifications {
    # Tell Explorer (file types) and new programs (PATH) about the changes. Optional.
    try {
        if (-not ("TdmsViewerSetup.Native" -as [type])) {
            Add-Type -Namespace TdmsViewerSetup -Name Native -MemberDefinition @'
[DllImport("shell32.dll")] public static extern void SHChangeNotify(int eventId, uint flags, IntPtr item1, IntPtr item2);
[DllImport("user32.dll", CharSet = CharSet.Unicode)]
public static extern IntPtr SendMessageTimeout(IntPtr hWnd, uint msg, UIntPtr wParam, string lParam, uint flags,
                                               uint timeout, out UIntPtr result);
'@
        }
        [TdmsViewerSetup.Native]::SHChangeNotify(0x08000000, 0, [IntPtr]::Zero, [IntPtr]::Zero)  # file types changed
        $r = [UIntPtr]::Zero
        [void][TdmsViewerSetup.Native]::SendMessageTimeout([IntPtr]0xffff, 0x1A, [UIntPtr]::Zero, "Environment", 2,
                                                          3000, [ref]$r)  # WM_SETTINGCHANGE to all windows
    } catch {
        Write-Verbose "Notifications not sent: $_"
    }
}

function Assert-NotRunning {
    # Windows locks the files of a running program: an update or removal would fail half way.
    $running = @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        try { $_.Path -and $_.Path.StartsWith($Venv, [StringComparison]::OrdinalIgnoreCase) } catch { $false }
    })
    if ($running.Count -gt 0) { throw "TDMS Viewer is running. Close it, then run this script again." }
}

# -- uninstall ----------------------------------------------------------------------

if ($Uninstall) {
    Assert-NotRunning
    if (Test-Path -LiteralPath $Shortcut) { Remove-Item -LiteralPath $Shortcut -Force }
    $hkcu = [Microsoft.Win32.Registry]::CurrentUser
    $hkcu.DeleteSubKeyTree("Software\Classes\$ProgId", $false)
    $hkcu.DeleteSubKeyTree("Software\Classes\$AppKey", $false)
    $ext = $hkcu.OpenSubKey("Software\Classes\.tdms", $true)
    if ($null -ne $ext) {
        try {
            if ($ext.GetValue("") -eq $ProgId) { $ext.DeleteValue("", $false) }  # only our own default
            $owp = $ext.OpenSubKey("OpenWithProgids", $true)
            if ($null -ne $owp) { try { $owp.DeleteValue($ProgId, $false) } finally { $owp.Close() } }
        } finally { $ext.Close() }
    }
    $old = Get-UserPath
    $new = ($old -split ";" | Where-Object { $_ -and ($_.TrimEnd("\") -ne $Bin) }) -join ";"
    if ($new -ne $old) { Set-UserPath $new }
    if (Test-Path -LiteralPath $Root) { Remove-Item -LiteralPath $Root -Recurse -Force }
    Send-Notifications
    Write-Host "TDMS Viewer removed."
    exit 0
}

# -- install or update --------------------------------------------------------------

if (-not (Test-Path -LiteralPath (Join-Path $Src "tdmsviewer\app.py"))) {
    throw "Run this script from packaging\ in the TDMSViewer folder (not found: $Src\tdmsviewer)."
}
Assert-NotRunning
$py = Get-PythonCommand
$pyArgs = @($py | Select-Object -Skip 1)
Write-Host "Python: $(& $py[0] @pyArgs -c 'import sys; print(sys.executable, sys.version.split()[0])')"

New-Item -ItemType Directory -Force -Path $Root | Out-Null
if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Host "Making the virtual environment in $Venv ..."
    Invoke-Checked "Making the virtual environment" $py[0] ($pyArgs + @("-m", "venv", $Venv))
}
Write-Host "Installing TDMS Viewer and its packages (first time: about 1 minute) ..."
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
Invoke-Checked "Updating pip" $VenvPython @("-m", "pip", "install", "--quiet", "--upgrade", "pip")
# The build file of an earlier copy is not known to pip: remove it, or pip leaves a stale folder.
$stamp = Join-Path $Venv "Lib\site-packages\tdmsviewer\_build.txt"
if (Test-Path -LiteralPath $stamp) { Remove-Item -LiteralPath $stamp -Force }
$spec = "$Src[pyside6,hdf5]"
if ($Link) {
    Invoke-Checked "Installing" $VenvPython @("-m", "pip", "install", "--quiet", "-e", $spec)
} else {
    Invoke-Checked "Installing" $VenvPython @("-m", "pip", "install", "--quiet", $spec)
    # Replace the copy with the code of this folder, also if the version number is the same.
    Invoke-Checked "Installing the code of this folder" $VenvPython @(
        "-m", "pip", "install", "--quiet", "--no-deps", "--force-reinstall", $Src)
    # Build number of this folder into the copy (-I: import the copy, not this folder).
    Invoke-Checked "Writing the build number" $VenvPython @("-I", "-m", "tdmsviewer.buildinfo", "--stamp", $Src)
}
if (-not (Test-Path -LiteralPath $GuiExe)) { throw "The installation has no $GuiExe." }

Invoke-Checked "Making the icon" $VenvPython @((Join-Path $PSScriptRoot "make_ico.py"),
                                              (Join-Path $Src "tdmsviewer\icon.svg"), $Ico)

# Start menu entry.
$shell = New-Object -ComObject WScript.Shell
$lnk = $shell.CreateShortcut($Shortcut)
$lnk.TargetPath = $GuiExe
$lnk.IconLocation = "$Ico,0"
$lnk.Description = "Fast viewer and converter for NI TDMS files"
$lnk.WorkingDirectory = [Environment]::GetFolderPath("MyDocuments")
$lnk.Save()

# .tdms files: the viewer is in "Open with". Windows keeps the default program that the
# user chose; the viewer becomes the default only if .tdms has no program yet.
$default = Get-TdmsDefault
$open = "`"$GuiExe`" `"%1`""
Set-ClassValue $ProgId "" "TDMS file"
Set-ClassValue "$ProgId\DefaultIcon" "" "`"$Ico`",0"
Set-ClassValue "$ProgId\shell\open\command" "" $open
Set-ClassValue ".tdms\OpenWithProgids" $ProgId ""
Set-ClassValue $AppKey "FriendlyAppName" "TDMS Viewer"
Set-ClassValue "$AppKey\DefaultIcon" "" "`"$Ico`",0"
Set-ClassValue "$AppKey\SupportedTypes" ".tdms" ""
Set-ClassValue "$AppKey\shell\open\command" "" $open
if (-not $default) { Set-ClassValue ".tdms" "" $ProgId }

# Command "tdmsviewer" (also: tdmsviewer --to hdf5 file.tdms). Only this folder goes on the
# PATH, not the virtual environment (its python.exe would hide another Python). The path is
# relative to the .cmd file: a user name with non-ASCII letters cannot break it.
New-Item -ItemType Directory -Force -Path $Bin | Out-Null
Set-Content -LiteralPath (Join-Path $Bin "tdmsviewer.cmd") -Encoding Ascii -Value @(
    "@echo off", "`"%~dp0..\venv\Scripts\tdmsviewer.exe`" %*")
$old = Get-UserPath
$entries = @($old -split ";" | Where-Object { $_ })
$onPath = @($entries | Where-Object { $_.TrimEnd("\") -eq $Bin }).Count -gt 0
if ($NoPath -and $onPath) {
    # -NoPath after an install with the command: remove the command from the PATH.
    Set-UserPath (@($entries | Where-Object { $_.TrimEnd("\") -ne $Bin }) -join ";")
} elseif (-not $NoPath -and -not $onPath) {
    Set-UserPath (($entries + $Bin) -join ";")
}
Send-Notifications

Write-Host ""
Invoke-Checked "Checking the installed viewer" $CliExe @("--version")
Write-Host "Installed: Start menu > TDMS Viewer. Double-click .tdms files (if Windows asks: TDMS Viewer,"
Write-Host "Always). Command in new terminals: tdmsviewer [file.tdms], tdmsviewer --to hdf5 file.tdms"
if ($default -and $default -ne $ProgId) {
    Write-Host "Another program opens .tdms files now ($default). To change it: right-click a .tdms file >"
    Write-Host "Open with > Choose another app > TDMS Viewer > Always."
}

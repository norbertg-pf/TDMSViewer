#!/usr/bin/env bash
# Install or update TDMS Viewer for the current user on Ubuntu (22.04 or later).
#
#   packaging/install-ubuntu.sh             install (sudo: Qt system libraries)
#   packaging/install-ubuntu.sh --no-apt    update: install the code of this folder again
#   packaging/install-ubuntu.sh --link      double-click runs this folder (git pull updates it)
#   packaging/install-ubuntu.sh --uninstall
#
# What it does:
#   1. Installs the Qt system libraries (needs sudo, skip with --no-apt).
#   2. Creates a virtual environment in ~/.local/share/tdmsviewer/venv.
#   3. Installs TDMS Viewer from this folder and its Python packages into it:
#      a copy with its build number (default), or a link to this folder (--link).
#   4. Adds the "tdmsviewer" command, a menu entry, and opens .tdms files
#      with a double-click.
# A double-click runs the installed copy: after new code (git pull), run this
# script again with --no-apt. Help > About and "tdmsviewer --version" show the
# version and build number of the viewer that runs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(dirname "$HERE")"
PREFIX="${HOME}/.local"
VENV="${PREFIX}/share/tdmsviewer/venv"
BIN="${PREFIX}/bin"
APPS="${PREFIX}/share/applications"
ICONS="${PREFIX}/share/icons/hicolor/scalable/apps"
MIME="${PREFIX}/share/mime"

APT=1
LINK=0
UNINSTALL=0
for arg in "$@"; do
    case "${arg}" in
        --no-apt) APT=0 ;;
        --link) LINK=1 ;;
        --uninstall) UNINSTALL=1 ;;
        *) echo "Unknown option: ${arg} (use --no-apt, --link or --uninstall)" >&2; exit 2 ;;
    esac
done

if [[ "${UNINSTALL}" == 1 ]]; then
    rm -rf "${PREFIX}/share/tdmsviewer" "${BIN}/tdmsviewer" "${APPS}/tdmsviewer.desktop" \
           "${ICONS}/tdmsviewer.svg" "${MIME}/packages/tdmsviewer-mime.xml"
    update-mime-database "${MIME}" >/dev/null 2>&1 || true
    update-desktop-database "${APPS}" >/dev/null 2>&1 || true
    echo "TDMS Viewer removed."
    exit 0
fi

if [[ "${APT}" == 1 ]]; then
    sudo apt-get install -y python3-venv libegl1 libgl1 libxkbcommon-x11-0 libxcb-cursor0 \
        libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libxcb-xinerama0 libxcb-randr0 \
        libxcb-render-util0 libxcb-image0 libfontconfig1 libdbus-1-3
fi

python3 -m venv "${VENV}"
"${VENV}/bin/python" -m pip install --upgrade pip >/dev/null
# The build file of an earlier copy is not known to pip: remove it, or pip leaves a stale folder.
SITE="$("${VENV}/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
rm -f "${SITE}/tdmsviewer/_build.txt"
if [[ "${LINK}" == 1 ]]; then
    "${VENV}/bin/python" -m pip install -e "${SRC}[pyside6,hdf5]"
else
    "${VENV}/bin/python" -m pip install "${SRC}[pyside6,hdf5]"
    # Replace the copy with the code of this folder, also if the version number is the same.
    "${VENV}/bin/python" -m pip install --no-deps --force-reinstall "${SRC}" >/dev/null
    # Build number of this folder into the copy (-I: import the copy, not this folder).
    "${VENV}/bin/python" -I -m tdmsviewer.buildinfo --stamp "${SRC}" >/dev/null
fi

mkdir -p "${BIN}" "${APPS}" "${ICONS}" "${MIME}/packages"
ln -sf "${VENV}/bin/tdmsviewer" "${BIN}/tdmsviewer"
# Full path in the menu entry: a double-click works also if ~/.local/bin is not in PATH.
sed "s|^Exec=tdmsviewer |Exec=${BIN}/tdmsviewer |" "${HERE}/tdmsviewer.desktop" > "${APPS}/tdmsviewer.desktop"
chmod 644 "${APPS}/tdmsviewer.desktop"
install -m 644 "${HERE}/tdmsviewer.svg" "${ICONS}/tdmsviewer.svg"
install -m 644 "${HERE}/tdmsviewer-mime.xml" "${MIME}/packages/tdmsviewer-mime.xml"
update-mime-database "${MIME}" >/dev/null 2>&1 || true
update-desktop-database "${APPS}" >/dev/null 2>&1 || true
xdg-mime default tdmsviewer.desktop application/x-tdms >/dev/null 2>&1 || true

echo "Installed: $("${VENV}/bin/tdmsviewer" --version)"
echo "Start it with: tdmsviewer [file.tdms], or double-click a .tdms file."
case ":${PATH}:" in *":${BIN}:"*) ;; *) echo "Note: add ${BIN} to PATH (log out and in on Ubuntu).";; esac

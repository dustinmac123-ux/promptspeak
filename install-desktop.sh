#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$HOME/.local/share/applications"
mkdir -p "$APP_DIR"

cat > "$APP_DIR/PromptSpeak.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=PromptSpeak
Comment=Turn your spoken or typed thoughts into clean, structured AI prompts
Exec="$SCRIPT_DIR/promptspeak.sh"
Path=$SCRIPT_DIR
Icon=audio-input-microphone
Terminal=false
Categories=Utility;Audio;Development;
EOF

chmod +x "$APP_DIR/PromptSpeak.desktop" "$SCRIPT_DIR/promptspeak.sh" "$SCRIPT_DIR/run.py"
echo "Installed desktop launcher to $APP_DIR/PromptSpeak.desktop"

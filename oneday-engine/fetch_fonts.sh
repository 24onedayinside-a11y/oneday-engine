#!/bin/sh
set -e
mkdir -p fonts
B=https://raw.githubusercontent.com/google/fonts/main/ofl
curl -sL -o fonts/Lora-Variable.ttf "$B/lora/Lora%5Bwght%5D.ttf"
curl -sL -o fonts/Lora-Italic-Variable.ttf "$B/lora/Lora-Italic%5Bwght%5D.ttf"
curl -sL -o fonts/Poppins-Medium.ttf "$B/poppins/Poppins-Medium.ttf"
curl -sL -o fonts/Poppins-Bold.ttf "$B/poppins/Poppins-Bold.ttf"
cp /usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf fonts/ 2>/dev/null || curl -sL -o fonts/DejaVuSansMono-Bold.ttf https://github.com/dejavu-fonts/dejavu-fonts/raw/master/ttf/DejaVuSansMono-Bold.ttf

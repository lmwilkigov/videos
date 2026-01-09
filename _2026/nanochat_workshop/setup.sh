#!/bin/bash
# Nanochat Workshop Setup Script
# Run this on a Mac with sudo access to set up the manimgl environment

set -e

echo "=== Nanochat Workshop Setup ==="
echo ""

# Check for Homebrew
if ! command -v brew &> /dev/null; then
    echo "Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi

echo "1. Installing system dependencies..."
brew install pango cairo ffmpeg pkg-config

echo ""
echo "2. Installing LaTeX (BasicTeX - requires sudo)..."
brew install --cask basictex

echo ""
echo "3. Updating PATH for LaTeX..."
eval "$(/usr/libexec/path_helper)"

# Add to shell config if not already there
if ! grep -q "path_helper" ~/.zshrc 2>/dev/null; then
    echo 'eval "$(/usr/libexec/path_helper)"' >> ~/.zshrc
    echo "Added path_helper to ~/.zshrc"
fi

echo ""
echo "4. Installing Python dependencies..."
pip install --upgrade pip
pip install manimgl manimpango pyglet

echo ""
echo "5. Verifying installation..."
echo -n "   LaTeX: "
which latex && echo "OK" || echo "NOT FOUND - restart terminal and re-run"

echo -n "   manimgl: "
which manimgl && echo "OK" || echo "NOT FOUND"

echo -n "   pango: "
pkg-config --exists pango && echo "OK" || echo "NOT FOUND"

echo ""
echo "=== Setup Complete ==="
echo ""
echo "To run the workshop scenes:"
echo "  cd $(dirname "$0")/../.."
echo "  manimgl _2026/nanochat_workshop/training_visuals.py LossCurveScene"
echo ""
echo "If LaTeX is not found, restart your terminal first."

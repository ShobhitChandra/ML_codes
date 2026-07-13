#!/bin/bash

echo "================================================"
echo "Pushing Updates to GitHub"
echo "Repository: https://github.com/ShobhitChandra/ML_codes.git"
echo "================================================"
echo ""

# Check if git is initialized
if [ ! -d ".git" ]; then
    echo "Initializing git repository..."
    git init
    git remote add origin https://github.com/ShobhitChandra/ML_codes.git
fi

# Remove .gitignore from git tracking (but keep local file)
echo "Step 1: Removing .gitignore from git tracking..."
git rm --cached .gitignore 2>/dev/null || echo ".gitignore not tracked yet"

# Add all files including previously ignored ones
echo ""
echo "Step 2: Adding all files to git..."
git add .

# Show what will be committed
echo ""
echo "Step 3: Files to be committed:"
git status

# Create commit
echo ""
echo "Step 4: Creating commit..."
git commit -m "Update: Added normalization techniques (Batch, Layer, RMS) and training diagnostics (dead ReLU detection, gradient monitoring). Updated README with comprehensive documentation. Removed .gitignore from repository."

# Push to GitHub
echo ""
echo "Step 5: Pushing to GitHub..."
git branch -M main
git push -u origin main --force

echo ""
echo "================================================"
echo "Done! Check your repository at:"
echo "https://github.com/ShobhitChandra/ML_codes"
echo ""
echo "Note: .gitignore has been removed from GitHub"
echo "but still exists locally for your convenience"
echo "================================================"

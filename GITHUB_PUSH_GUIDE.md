# 🚀 How to Push This Project to GitHub from VS Code

A complete step-by-step guide — from zero to a live GitHub repository.

---

## Prerequisites

Make sure these are installed on your machine:

| Tool | Check if installed | Download |
|------|--------------------|---------|
| Git | `git --version` | https://git-scm.com/downloads |
| VS Code | — | https://code.visualstudio.com |
| GitHub account | — | https://github.com/signup |

---

## Step 1 — Create a New Repository on GitHub

1. Go to **https://github.com** and sign in
2. Click the **+** icon (top-right) → **New repository**
3. Fill in:
   - **Repository name:** `Heart_Disease_Prediction_ANN`
   - **Description:** `Heart Disease Prediction using Artificial Neural Network — Final Year Project`
   - **Visibility:** Public (or Private)
   - ❌ Do NOT tick "Add README" or "Add .gitignore" (we already have them)
4. Click **Create repository**
5. **Copy the repository URL** shown — it looks like:
   ```
   https://github.com/YOUR_USERNAME/Heart_Disease_Prediction_ANN.git
   ```

---

## Step 2 — Open the Project in VS Code

1. Open **VS Code**
2. Go to **File → Open Folder**
3. Select your project folder: `Heart_Disease_Prediction_ANN/`
4. VS Code opens the folder — you should see all files in the Explorer panel

---

## Step 3 — Open the Integrated Terminal

In VS Code:
- Press `` Ctrl + ` `` (backtick) **OR**
- Go to **Terminal → New Terminal**

A terminal opens at the bottom of VS Code.

---

## Step 4 — Configure Git (first time only)

Run these commands in the terminal — replace with your GitHub details:

```bash
git config --global user.name "Your Name"
git config --global user.email "your@email.com"
```

Verify:
```bash
git config --global --list
```

---

## Step 5 — Initialise Git and Make First Commit

Run these commands **one by one** in the VS Code terminal:

```bash
# 1. Initialise git in the project folder
git init

# 2. Stage all files
git add .

# 3. Check what's staged (optional but recommended)
git status

# 4. Create the first commit
git commit -m "Initial commit: Heart Disease ANN project"
```

---

## Step 6 — Connect to GitHub and Push

```bash
# 1. Rename default branch to 'main'
git branch -M main

# 2. Add your GitHub repository as remote origin
#    (replace YOUR_USERNAME with your actual GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/Heart_Disease_Prediction_ANN.git

# 3. Push to GitHub
git push -u origin main
```

**You'll be prompted to authenticate:**
- A browser window may open asking you to authorise VS Code/Git
- OR you'll need to enter your GitHub username + Personal Access Token (PAT)

### Creating a Personal Access Token (PAT) — if asked for password

GitHub no longer accepts passwords for git operations. Use a PAT:

1. Go to **GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)**
2. Click **Generate new token (classic)**
3. Set:
   - Note: `VS Code Git`
   - Expiration: 90 days (or your preference)
   - Scopes: tick **repo** (full control)
4. Click **Generate token**
5. **Copy the token immediately** (you won't see it again!)
6. Use this token as your password when Git prompts for it

---

## Step 7 — Verify on GitHub

1. Go to `https://github.com/YOUR_USERNAME/Heart_Disease_Prediction_ANN`
2. You should see all your files:
   ```
   Heart_Disease_Prediction_ANN.ipynb
   app.py
   predict.py
   requirements.txt
   README.md
   .gitignore
   LICENSE
   GITHUB_PUSH_GUIDE.md
   ```

---

## Daily Workflow — Making Changes & Pushing Updates

After making any changes:

```bash
# See what changed
git status

# Stage changed files (. = all, or specify file)
git add .

# Commit with a descriptive message
git commit -m "Add hyperparameter tuning results"

# Push to GitHub
git push
```

---

## VS Code Source Control Panel (Alternative to Terminal)

VS Code has a built-in Git UI — the **Source Control** panel (Ctrl+Shift+G):

1. After making changes, open **Source Control** (branch icon in left sidebar)
2. You'll see changed files listed
3. Click **+** next to each file to stage, OR click **+** next to "Changes" to stage all
4. Type a commit message in the text box
5. Click **✓ Commit**
6. Click **Sync Changes** (or the ↑ icon) to push

---

## Useful Git Commands Reference

```bash
git status                    # See current state
git log --oneline             # View commit history
git diff                      # See unstaged changes
git add filename.py           # Stage a specific file
git add .                     # Stage all changes
git commit -m "your message"  # Commit staged changes
git push                      # Push to GitHub
git pull                      # Pull latest from GitHub
git branch                    # List branches
git checkout -b feature/name  # Create new branch
```

---

## Recommended VS Code Extensions for This Project

Install these from the Extensions panel (Ctrl+Shift+X):

| Extension | Purpose |
|-----------|---------|
| **Python** (Microsoft) | Python language support |
| **Jupyter** (Microsoft) | Run .ipynb notebooks in VS Code |
| **GitLens** | Enhanced Git features, blame, history |
| **GitHub Pull Requests** | Manage PRs from VS Code |
| **Pylance** | Fast Python type checking |

---

## Troubleshooting

**"fatal: not a git repository"**  
→ Run `git init` first (Step 5)

**"remote origin already exists"**  
→ Run `git remote remove origin` then add it again

**"src refspec main does not match any"**  
→ Make sure you have at least one commit: `git commit -m "Initial commit"`

**Authentication failed**  
→ Use a Personal Access Token (PAT) instead of your password — see Step 6

**Large file rejected (>100MB)**  
→ Add it to `.gitignore` — model `.keras` and `.pkl` files are already excluded

---

*Happy pushing! 🚀*

# Start here (for the team)

Goal: on 10 December every one of us can explain the whole project and answer the commission's questions.
The fastest way to get there is to let an AI read the project and quiz you.

## 1. Get the project

Everyone has write access to the private repo https://github.com/kriksciunask/nudge (log in to GitHub first).

- **Easiest, no git:** open the repo page → green **Code** button → **Download ZIP** → unzip.
  Download it again after big changes.
- **With git** (stays up to date):
  ```bash
  git clone https://github.com/kriksciunask/nudge.git
  cd nudge
  git pull        # run this every time before you study, to get the latest version
  ```
- Just want to click the demo? https://cns3zgahrf7b4iv3dwkpgj.streamlit.app/ (it may take ~30 s to wake up).

Not in the repo: the raw data (too big) and the lecturer's slides (not ours to publish). Ask Kristupas if you need them.

## 2. Learn it with an AI

**Option A: an AI coding tool** (Claude Code, Codex, Cursor). Open the `nudge` folder in it. It reads `CLAUDE.md`
(or `AGENTS.md`) by itself, plus any file it needs. Then paste the prompt below.

**Option B: a chat AI** (claude.ai, ChatGPT, Gemini). Start a new chat (or a Claude Project), upload these 4 files
and paste the prompt below:

| File | What's in it |
| --- | --- |
| `CLAUDE.md` | The whole brief: idea, data, models, decisions and why, results |
| `docs/report.md` | The report: problem, data, models, results, five failures, limits |
| `docs/how-to-read-the-score.md` | What the demo's % means, why it never reaches 100%, where Nudge steps in |
| `docs/course-map.md` | Which lecture slide each part comes from, in the lecturer's notation |

## 3. The prompt to paste

> I'm [your name], a member of a 5-person student group. My role is [Data / Main model / Comparison / Demo and
> GitHub / Story and slides]. The files describe our project Nudge (the brief was written for our teammate
> Kristupas, so ignore the parts about him). I know Python up to loops and if-statements.
> Teach me the project so I can present it and answer the lecturer's and Hostinger's questions on 10 December.
> 1. Explain it in 5 short steps, from the problem to the demo, in plain words.
> 2. Then go deeper into my role, and connect each part to the course slide it comes from (course-map.md).
> 3. Then quiz me one question at a time, like a strict lecturer, and correct my answers. Include the hard ones:
>    why a Transformer if logistic regression is almost as good, what the % means, and how we know the discount
>    actually causes sales.
> Use only what is in the files. If something isn't in them, say so instead of guessing.

## 4. What everyone must be able to answer

1. What problem does Nudge solve, and for whom? (Report section 1–2)
2. What is one "word" of a visit, and what is the label? (Report section 3)
3. How does the Transformer work, in one minute? Attention = softmax(QKᵀ/√d)V. (Report section 4, course-map)
4. Why compare against logistic regression and an RNN, and what did we find? (Report section 5)
5. What does the 24% in the demo mean? (how-to-read-the-score.md)
6. The five failures. (Report section 6)
7. What we can't prove, and the A/B test we propose. (Report section 9)

Around 2 December each of us explains our part to the others in 5 minutes.

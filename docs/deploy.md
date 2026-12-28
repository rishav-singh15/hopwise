# Put the app online

The app runs on [Streamlit Community Cloud](https://share.streamlit.io), which is free for public repos.

1. Push this repo to GitHub as a public repo.
2. On [share.streamlit.io](https://share.streamlit.io), choose **Create app** and pick the repo.
   - Branch: `main`
   - Main file path: `app/main.py`
   - Under **Advanced settings**, Python version 3.12 or 3.13. The app was tested with both.
3. Open the link on another computer and on a phone. Press **Run live** on the Map page once.
4. Put the link into `README.md`.

## Good to know

- **Sleep.** An app without visitors for 12 hours goes to sleep. Open it an hour before you show it to someone.
- **First run.** After a restart, the engine compiles for about 8 seconds in the background. Saved results show at once.
- **Memory.** The app needs about 300 MB. The documented limits were 690 MB to 2.7 GB in February 2024 and
  [can change](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app).
- **Limits of the online app.** 4,000 neurons, 60 seconds per run, and 2 runs at the same time. They are at the top of
  `app/engine.py`.
- **Another Python version later.** The app has to be deleted and deployed again.

## Before a release

```bash
pytest
HOPWISE_NETWORKS=path/to/networks pytest -m study
```

Then update [release_checks.md](release_checks.md). If the engine changed, also run `python scripts/precompute.py`.

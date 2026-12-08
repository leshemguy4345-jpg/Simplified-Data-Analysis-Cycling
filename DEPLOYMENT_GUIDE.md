# Put Cycling FIT Lab on the web

This folder is ready to deploy with Streamlit Community Cloud.

## What you need

1. A free GitHub account.
2. A Streamlit Community Cloud account.

## Step 1 - Create a GitHub repository

1. Go to GitHub and create a new repository.
2. A private repository is a good choice while the app is still under development.
3. Upload all files and folders from this project folder to the repository. Keep the folder structure exactly as it is.
4. Confirm that `app.py`, `requirements.txt`, the `src` folder, and the `.streamlit` folder are in the repository.

## Step 2 - Connect Streamlit to GitHub

1. Go to `share.streamlit.io`.
2. Sign in and connect your GitHub account when prompted.
3. Give Streamlit access to the repository containing Cycling FIT Lab.

## Step 3 - Deploy

1. In Streamlit Community Cloud, click **Create app**.
2. Choose **Yup, I have an app**.
3. Select your GitHub repository.
4. Select the `main` branch.
5. For the entrypoint/main file, enter `app.py`.
6. Choose an app URL if you want a memorable `streamlit.app` address.
7. Click **Deploy**.

The site will install the packages listed in `requirements.txt` and then start the app.

## Step 4 - Share

When deployment finishes, Streamlit gives the app a URL ending in `.streamlit.app`. Share that URL with users.

## Updating the website later

The GitHub repository becomes the source of the public app. When you update the code in GitHub, Streamlit Community Cloud redeploys the app automatically.

## Privacy note

FIT files can contain GPS coordinates, routes, timestamps, and other personal activity data. This version does not intentionally write uploaded FIT files to a database or save them to project storage. Uploaded data is processed for the active app session. For research-participant, clinical, or otherwise sensitive data, use hosting and governance approved by the relevant institution rather than assuming a public prototype is suitable.

## Local use still works

macOS/Linux:

```bash
bash run_mac_linux.sh
```

Windows:

```text
run_windows.bat
```

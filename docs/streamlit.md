# Hosting on Streamlit Community Cloud

`streamlit_app/streamlit_app.py` is a page with the same model code and the same `v3-int8` as the Flask
app. It has no API and no feedback form. Checked on Streamlit's pages on 24 December 2026.

| | |
|---|---|
| Price | [free](https://docs.streamlit.io/deploy/streamlit-community-cloud). The docs do not mention a card |
| Sleep | [after 12 hours without visitors](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app). Any visitor wakes it with the button "Yes, get this app back up!" |
| Memory | 690 MB guaranteed, 2.7 GB at most (Streamlit's figures from February 2024) |
| CPU | 0.078 to 2 cores, so the speed varies |
| Python | [3.12 by default](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy). Choose **3.13**, which the tests use |
| Private repository | works, but Streamlit asks for GitHub's [`repo` permission](https://docs.streamlit.io/deploy/streamlit-community-cloud/status), which covers all your private repositories |
| Public page | [App settings > Sharing](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app). From a private repository it starts private |
| Location | United States. Streamlit collects its own usage statistics, and this cannot be turned off there |

Measured here in a container with 1 core and 690 MB: 427 MB after 10 visitors, 0.2 to 0.3 s for one answer,
1.3 to 1.7 s with 8 visitors at once.

## Try it on your computer

```powershell
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/streamlit_app.py
```

## Go live

1. Push `main` to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub. For a private repository:
   your name (top left) > **Settings** > **Linked accounts** > **Source control** > **Connect here**.
3. **Create app** > **Yup, I have an app**. Repository `fairflag-ai-text-detector`, branch `main`, file
   `streamlit_app/streamlit_app.py`. Choose an address.
4. **Advanced settings** > Python **3.13**. No secrets are needed. Deploy.
5. When it runs: **Share** > **Make this app public**. Test the address in a private browser window.

Every push to `main` updates the page. To take it offline, delete the app at share.streamlit.io. To go back
to an earlier state, revert the commit and push.

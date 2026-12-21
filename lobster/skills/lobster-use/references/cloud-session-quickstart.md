# Managed Cloud Session Quick Start — npm Only

Use this route only for a managed Cloud session, not to set up local Python
Lobster AI using a Cloud account. These examples use the npm package
`@omics-os/cli` (command `omics-os`), not Python's binary:

```bash
npm install -g @omics-os/cli  # only with permission
omics-os login --device  # user authorizes the displayed URL/code
omics-os status
omics-os lobster chat
omics-os lobster query --json "Describe the data available in this session"
```

Device login still needs a human browser approval; do not automate passwords or
copy credentials into prompts. Sign-in writes the npm CLI's own credentials
under `~/.config/omics-os/` (Python Lobster neither reads nor changes them);
obtain permission for that location. For npm's headless
Cloud-session automation, provide `OMICS_OS_API_KEY` through the environment;
Python's local gateway key uses the same name. npm login is not a
substitute for installing and configuring Python. A stored credential file is
not proof that authentication still works; inspect status from the selected client.

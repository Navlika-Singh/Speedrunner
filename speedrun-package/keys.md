# Setup: keys & machine access

We've sent your credentials as **one-time, burn-after-reading links** — each opens
**once**, then is gone. Open them when you're ready to save the contents, not before.

- **OpenRouter API key:** <https://uk.onetimesecret.com/secret/as9zkyjzlg4oi5g9hggzdjikfti5qmdjj6u9iufr051pn6shmy8dkue467ch63>
- **SSH key for the machine:** <https://uk.onetimesecret.com/secret/5l7c9p6tiwh274zwg773tj1yyk6tuevtv0jnx5p7k3xqm7o7yuvw8wdanom7od>

> Each link works only once. Copy/save the contents immediately. If a link is
> already spent or doesn't load, just let us know and we'll send a fresh one.

## Connecting to the machine

Machine IP: `134.112.57.51`

1. Save the SSH key (from the link above) to a file, e.g. `machine.pem`.
2. Restrict its permissions (SSH refuses keys that are too open):
```bash
   chmod 400 machine.pem
```
3. Connect:
```bash
   ssh -i machine.pem azureuser@IP
```

## OpenRouter

Use the API key for coding assistants and exploration —
see the exercise brief for what counts toward the scored run.

---

Any trouble getting set up, just reach out — happy to help.
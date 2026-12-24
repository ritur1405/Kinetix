# Kinetix frontend

This directory contains the React and TypeScript frontend for Kinetix.

## Development

```bash
npm install
npm run dev
```

The app connects to `http://localhost:8000` by default. Configure the API URL and Google Sign-In client ID in `.env`:

```dotenv
VITE_API_URL=http://localhost:8000
VITE_GOOGLE_CLIENT_ID=your-google-oauth-web-client-id
```

## Commands

```bash
npm run dev
npm run build
npm run lint
npm run preview
```

See the [root README](../README.md) for the complete setup, backend configuration, and API documentation.

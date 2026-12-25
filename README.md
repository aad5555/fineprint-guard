# FinePrint Guard

Plain-language consumer document checker for bills, warranty cards, receipts, rental clauses, and service notices. Uses the Gemini API directly via `@google/genai` with no Google Cloud project, Vertex AI, Firebase, or billing SDK dependencies.

## Run Locally

**Prerequisites:** Node.js 22+ and npm.

1. Install dependencies:
   ```bash
   npm install
   ```
2. Provide a Gemini API key (pick either option — never hardcode it):
   - **Option A — `.env.local` or `.env` file (recommended):**
     ```bash
     cp .env.example .env.local
     ```
     Edit `.env.local` and set `GEMINI_API_KEY=your_key_here`.
   - **Option B — Browser input box:** Leave `.env.local` unset and paste your key directly into the **Gemini API key** box in the app. It is stored only in the current browser tab's `sessionStorage` and sent to your local Express server per request.
   - Shell environment variables (`GEMINI_API_KEY=... npm run dev`) also work and take precedence over `.env.local` and `.env`.
3. Start the dev server:
   ```bash
   npm run dev
   ```
4. Open [http://localhost:3000](http://localhost:3000) in your browser.

## Production Build & Tests

```bash
npm run lint    # Type-check with TypeScript
npm test        # Run unit tests
npm run build   # Build frontend into dist/
NODE_ENV=production npm start
```

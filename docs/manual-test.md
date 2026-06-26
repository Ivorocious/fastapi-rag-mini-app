# Manual Test Checklist

This checklist verifies the live Gemini + Chroma flow. Automated tests mock
Gemini calls, so live testing requires `GEMINI_API_KEY` in `.env`.

## 1. Start the API

```powershell
.venv\Scripts\python.exe -m uvicorn rag_mini_app.main:app --reload
```

Open these URLs:

- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8000/health`

`GET /` returns `404` because this is an API-only project.

## 2. Upload a Sample Document

```powershell
curl.exe -X POST http://127.0.0.1:8000/documents/upload `
  -F "file=@sample-documents/rag-mini-app-overview.txt;type=text/plain"
```

Save the returned `document_id` for later requests.

## 3. List Documents

```powershell
curl.exe http://127.0.0.1:8000/documents
```

## 4. Search Retrieved Chunks

PowerShell handles JSON most reliably with `Invoke-RestMethod`:

```powershell
$body = Get-Content .\sample-requests\search.json -Raw
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/search `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

## 5. Query for an Answer

```powershell
$body = Get-Content .\sample-requests\query.json -Raw
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/query `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

The answer should include numbered citations such as `[1]`, and the response
should include a matching `sources` array.

## 6. Inspect the Document

Replace `<document_id>` with the id returned by upload.

```powershell
curl.exe http://127.0.0.1:8000/documents/<document_id>
```

## 7. Delete the Document

```powershell
curl.exe -X DELETE http://127.0.0.1:8000/documents/<document_id>
```

Deletion removes local JSON metadata and matching Chroma chunks.

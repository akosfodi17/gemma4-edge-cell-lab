# Élesítési & Ellenőrzési Kézikönyv (Preflight Checklist)

Ez a lista biztosítja, hogy a rendszer **egyszerűen, kiszámíthatóan és ellenőrizhetően** elinduljon élesben.

---

## 1. Milyen fiókokat / kulcsokat kell összegyűjtened? (5 db)

| # | Szolgáltatás | Régió / Beállítás | Mit kell bemásolni a `deploy/.env.production`-ba? |
|---|---|---|---|
| 1 | **EU VPS** (pl. Hetzner Cloud CX22, ~2 500 Ft/hó) | Németország (Falkenstein / Nürnberg) | Saját domain DNS `A` rekord → VPS IP (`APP_DOMAIN`) |
| 2 | **Supabase** | **EU Central (Frankfurt)** | `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY` + futtasd le a `deploy/supabase/schema.sql`-t! |
| 3 | **EU GPU (MedGemma 2)** (RunPod EU / Modal EU / saját GPU) | EU régió (`vllm/vllm-openai` + `google/medgemma-2-E4B-it`) | `MEDGEMMA2_API_URL`, `MEDGEMMA2_API_KEY`, `MEDGEMMA2_MODEL` |
| 4 | **Stripe** | Magyar cég / HUF előfizetés | `STRIPE_SECRET_KEY`, `STRIPE_WEBHOOK_SECRET` (webhook URL: `https://<DOMAIN>/api/billing/webhook/stripe`) |
| 5 | **Billingo** (vagy Számlázz.hu) | NAV Online Számla összekötve | `BILLINGO_API_KEY`, `BILLINGO_BLOCK_ID` |

---

## 2. Indítás 3 parancsban (EU VPS-en)

```bash
git clone https://github.com/akosfodi17/gemma4-edge-cell-lab.git
cd gemma4-edge-cell-lab
cp deploy/.env.production.example deploy/.env.production
# Töltsd ki a kulcsokat, majd:
docker compose -f deploy/docker-compose.prod.yml --env-file deploy/.env.production up -d --build
```

---

## 3. Automatikus ellenőrzés indulás után (1 parancs!)

Nyisd meg vagy hívd meg a beépített **Readiness Ellenőrző** végpontot:

```bash
curl -s https://<SAJÁT_DOMAIN>/api/system/readiness | jq
```

**Mit ellenőriz ez automatikusan?**
- `secret_key_hardened` — le van-e cserélve az alapértelmezett fejlesztői titkos kulcs
- `cors_restricted` — le van-e szűkítve a CORS a saját domainre
- `medgemma2_live` — válaszol-e az élő EU MedGemma 2 GPU végpont
- `supabase_configured` — be vannak-e kötve a Supabase kulcsok
- `stripe_configured` — élesítve van-e a Stripe API + Webhook aláírás
- `billingo_configured` — be van-e kötve az automatikus magyar e-számlázás

Minden zöld (`ready: true`) → **a rendszer indulásra kész!**

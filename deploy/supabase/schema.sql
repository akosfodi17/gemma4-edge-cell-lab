-- ============================================================================
-- LeletÉrtő & MedGemma Praxis Studio — Supabase PostgreSQL Schema (EU Frankfurt)
-- Run once in Supabase Dashboard -> SQL Editor -> New Query -> Run
-- Includes strict Row Level Security (RLS) for healthcare/GDPR compliance.
-- ============================================================================

create extension if not exists "pgcrypto";

-- 1. Organizations (B2B Labs, Clinics, GP Practices)
create table if not exists public.organizations (
  id uuid primary key default gen_random_uuid(),
  name text not null,
  subtitle text not null default '',
  logo_url text not null default '',
  footer_disclaimer text not null default 'A közérthető összefoglaló a laborlelet melléklete; szakorvosi jóváhagyással érvényes.',
  plan text not null default 'b2b_lab',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

-- 2. User Profiles (1:1 linked to Supabase auth.users)
create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  email text not null unique,
  full_name text not null default '',
  role text not null default 'b2c_user' check (role in ('b2c_user', 'b2b_clinician', 'org_admin', 'superadmin')),
  org_id uuid references public.organizations(id) on delete set null,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

-- 3. Subscriptions & Monthly Quotas
create table if not exists public.subscriptions (
  user_id uuid primary key references public.profiles(id) on delete cascade,
  tier text not null default 'free',
  monthly_quota integer not null default 3,
  used_this_month integer not null default 0,
  usage_month text not null default to_char(now() at time zone 'utc', 'YYYY-MM'),
  stripe_customer_id text,
  stripe_subscription_id text,
  status text not null default 'active',
  updated_at timestamptz not null default now()
);

-- 4. Saved Reports (PII-scrubbed only; never stores TAJ/raw names)
create table if not exists public.reports (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.profiles(id) on delete cascade,
  org_id uuid references public.organizations(id) on delete set null,
  report_type text not null check (report_type in ('lab', 'soap', 'vision')),
  profile_label text not null default 'Saját profil',
  title text not null,
  redacted_pii_count integer not null default 0,
  result_json jsonb not null,
  clinician_approved boolean not null default false,
  approved_by text,
  approved_at timestamptz,
  created_at timestamptz not null default now()
);
create index if not exists idx_reports_user_created on public.reports (user_id, created_at desc);
create index if not exists idx_reports_org_created on public.reports (org_id, created_at desc);

-- 5. Longitudinal Lab Observations (for B2C / B2B Trend Charts)
create table if not exists public.lab_observations (
  id uuid primary key default gen_random_uuid(),
  report_id uuid not null references public.reports(id) on delete cascade,
  user_id uuid not null references public.profiles(id) on delete cascade,
  profile_label text not null default 'Saját profil',
  loinc_code text not null,
  canonical_name text not null,
  value double precision not null,
  unit text not null default '',
  flag text not null default 'N',
  measured_at date not null default current_date
);
create index if not exists idx_obs_user_loinc_date on public.lab_observations (user_id, loinc_code, measured_at asc);

-- 6. Audit Logs (EU AI Act / MDR / GDPR traceability)
create table if not exists public.audit_logs (
  id uuid primary key default gen_random_uuid(),
  user_id uuid references public.profiles(id) on delete set null,
  actor_email text,
  action text not null,
  resource_id text,
  meta_json jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);
create index if not exists idx_audit_user_created on public.audit_logs (user_id, created_at desc);

-- 7. Billing Events (Idempotent Stripe / Barion webhook deduplication)
create table if not exists public.billing_events (
  event_id text primary key,
  provider text not null,
  event_type text not null,
  user_id uuid references public.profiles(id) on delete set null,
  invoice_number text,
  payload_json jsonb not null default '{}'::jsonb,
  processed_at timestamptz not null default now()
);

-- Auto-create profile + free subscription on Supabase Auth signup
create or replace function public.handle_new_user()
returns trigger
language plpgsql
security definer set search_path = public
as $$
begin
  insert into public.profiles (id, email, full_name)
  values (new.id, new.email, coalesce(new.raw_user_meta_data->>'full_name', split_part(new.email, '@', 1)))
  on conflict (id) do nothing;

  insert into public.subscriptions (user_id, tier, monthly_quota, used_this_month)
  values (new.id, 'free', 3, 0)
  on conflict (user_id) do nothing;
  return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
  after insert on auth.users
  for each row execute procedure public.handle_new_user();

-- ============================================================================
-- STRICT ROW LEVEL SECURITY (RLS)
-- ============================================================================
alter table public.organizations enable row level security;
alter table public.profiles enable row level security;
alter table public.subscriptions enable row level security;
alter table public.reports enable row level security;
alter table public.lab_observations enable row level security;
alter table public.audit_logs enable row level security;
alter table public.billing_events enable row level security;

-- Profiles: users only see and update their own profile
create policy "profiles_select_own" on public.profiles
  for select using (auth.uid() = id);
create policy "profiles_update_own" on public.profiles
  for update using (auth.uid() = id);

-- Organizations: members read their org; org_admin / b2b_clinician update their org
create policy "orgs_select_member" on public.organizations
  for select using (
    id in (select org_id from public.profiles where id = auth.uid() and org_id is not null)
  );
create policy "orgs_update_member" on public.organizations
  for update using (
    id in (select org_id from public.profiles where id = auth.uid() and role in ('b2b_clinician', 'org_admin'))
  );

-- Subscriptions: read-only for the user (mutations go through signed backend webhook / service_role)
create policy "subs_select_own" on public.subscriptions
  for select using (auth.uid() = user_id);

-- Reports: owner (or same B2B organization) can access; delete allowed for GDPR right-to-erasure
create policy "reports_select_own_or_org" on public.reports
  for select using (
    auth.uid() = user_id
    or (org_id is not null and org_id in (select org_id from public.profiles where id = auth.uid()))
  );
create policy "reports_insert_own" on public.reports
  for insert with check (auth.uid() = user_id);
create policy "reports_update_own_or_org" on public.reports
  for update using (
    auth.uid() = user_id
    or (org_id is not null and org_id in (select org_id from public.profiles where id = auth.uid()))
  );
create policy "reports_delete_own" on public.reports
  for delete using (auth.uid() = user_id);

-- Lab observations: strictly own user
create policy "obs_all_own" on public.lab_observations
  for all using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- Audit logs: user can read own audit trail; inserts handled by backend service_role
create policy "audit_select_own" on public.audit_logs
  for select using (auth.uid() = user_id);

-- Private storage bucket for B2B clinic/lab logos
insert into storage.buckets (id, name, public)
values ('org-logos', 'org-logos', false)
on conflict (id) do nothing;

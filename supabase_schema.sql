-- Run in Supabase Dashboard > SQL Editor.
-- Keep the Supabase keys in Streamlit secrets, never in the GitHub repository.

create table if not exists public.predictions (
    id text primary key,
    created_at timestamptz not null,
    ticker text not null,
    company text,
    exchange text,
    horizon text,
    horizon_days integer,
    reference_price double precision,
    median_price double precision,
    low60 double precision,
    high60 double precision,
    low90 double precision,
    high90 double precision,
    expected_return_pct double precision,
    std_return_pct double precision,
    probability_positive_pct double precision,
    snapshot jsonb not null
);

create table if not exists public.prediction_outcomes (
    prediction_id text primary key references public.predictions(id) on delete restrict,
    checked_at timestamptz not null,
    actual_price double precision not null,
    actual_return_pct double precision not null,
    note text
);

alter table public.predictions enable row level security;
alter table public.prediction_outcomes enable row level security;

-- No anon/public policies are created. The Streamlit server uses the
-- SUPABASE_SERVICE_ROLE_KEY stored in Streamlit Secrets. That key bypasses RLS,
-- so keep it server-side only, require APP_PASSWORD, and NEVER commit it to GitHub.
-- Do not expose this key in browser-side code or share it with anyone.

-- Immutable Nifty 500 horizon-specific Top 25 ranking snapshots.
create table if not exists public.ranking_scans (
    scan_id text primary key,
    created_at timestamptz not null,
    horizon text not null,
    constituent_count integer not null,
    price_coverage integer not null,
    snapshot jsonb not null
);
alter table public.ranking_scans enable row level security;

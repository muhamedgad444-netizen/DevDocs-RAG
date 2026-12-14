# Supabase Row Level Security (RLS) & Auth Patterns

Supabase exposes your PostgreSQL database directly through PostgREST. Row Level Security (RLS) is the primary authorization layer that ensures each user can only read or modify rows they are allowed to access.

## Enabling Row Level Security

Whenever you create a table in the `public` schema, enable RLS immediately:

```sql
alter table public.projects enable row level security;
```

Once RLS is enabled on a table, PostgreSQL **denies all access by default** for the `anon` and `authenticated` roles until you explicitly create `CREATE POLICY` rules. Note that the `service_role` key bypasses RLS entirely, so it must only ever be used in trusted backend servers—never in browser code.

## Writing Policies with auth.uid()

Supabase injects the authenticated user's JWT claims into PostgreSQL session settings. Use `auth.uid()` to scope rows to their owner:

```sql
create policy "Users can view their own projects"
on public.projects
for select
to authenticated
using ((select auth.uid()) = owner_id);
```

Wrapping `auth.uid()` inside `(select auth.uid())` allows PostgreSQL's query planner to evaluate the user ID once per statement (an `initPlan`) instead of once per row, which significantly improves performance on large tables.

## USING vs WITH CHECK Clauses

PostgreSQL RLS policies distinguish between reading existing rows and validating new or modified rows:

- `USING`: Filters which existing rows are visible for `SELECT`, `UPDATE`, and `DELETE` operations.
- `WITH CHECK`: Validates new row data during `INSERT` and `UPDATE` operations. If a row fails `WITH CHECK`, PostgreSQL rejects the write with an RLS violation error.

For `INSERT` policies, only `WITH CHECK` is allowed. For `UPDATE` policies, include both `USING` (who can edit the row) and `WITH CHECK` (what the updated row is allowed to look like).

## Indexing Columns Used in RLS Policies

Because RLS policies append a `WHERE` predicate to every query automatically, unindexed policy columns cause full sequential scans. Always create a B-tree index on columns referenced in `USING` clauses—especially `owner_id`, `user_id`, or `organization_id`:

```sql
create index projects_owner_id_idx on public.projects (owner_id);
```

For multi-tenant membership checks (such as `organization_id in (select org_id from memberships where user_id = (select auth.uid()))`), add a composite index on `(user_id, org_id)` on the `memberships` table.

## Service Role vs Anon Key Security

Supabase projects provide two main API keys:

- **`anon` (publishable) key**: Safe to embed in frontend React apps. Every request runs under PostgreSQL's `anon` role (or `authenticated` when a user JWT is attached) and is strictly governed by RLS.
- **`service_role` (secret) key**: Grants full administrative access and **bypasses all RLS policies**. Use it only in backend ingestion scripts (`ingest.py`), FastAPI servers, or cron workers—never expose it in `VITE_*` frontend environment variables.

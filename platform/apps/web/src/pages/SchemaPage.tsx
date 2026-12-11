import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  ArrowRight,
  BarChart3,
  Columns3,
  Database,
  KeyRound,
  Link2,
  Network,
  RefreshCw,
  Search,
  Table2,
  TerminalSquare,
} from "lucide-react";
import { api } from "@/lib/api";
import { useAuth } from "@/context/AuthContext";
import {
  Badge,
  Button,
  Card,
  CodeBlock,
  EmptyState,
  InlineAlert,
  Input,
  Select,
  Spinner,
  useToast,
} from "@/components/ui";
import { cn } from "@/lib/format";
import type { DataSource, Relationship, SchemaResponse, TableInfo } from "@/types";

function kindBadge(kind: TableInfo["kind"]) {
  if (kind === "view") return <Badge variant="accent">view</Badge>;
  if (kind === "foreign") return <Badge variant="warning">foreign</Badge>;
  if (kind === "matview") return <Badge variant="neutral">matview</Badge>;
  return <Badge variant="outline">table</Badge>;
}

function tableIcon(kind: TableInfo["kind"]) {
  if (kind === "view") return <BarChart3 className="h-3.5 w-3.5 text-violet-500" />;
  if (kind === "foreign") return <Network className="h-3.5 w-3.5 text-amber-500" />;
  return <Table2 className="h-3.5 w-3.5 text-slate-400" />;
}

export function SchemaPage() {
  const { user } = useAuth();
  const { notify } = useToast();
  const navigate = useNavigate();
  const [sources, setSources] = useState<DataSource[]>([]);
  const [sourceId, setSourceId] = useState("");
  const [schema, setSchema] = useState<SchemaResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // The schema list changes size while searching/loading. Do not let browser
  // scroll anchoring move the user's page position to compensate.
  useEffect(() => {
    const root = document.documentElement;
    const previousOverflowAnchor = root.style.overflowAnchor;
    root.style.overflowAnchor = "none";
    return () => {
      root.style.overflowAnchor = previousOverflowAnchor;
    };
  }, []);

  useEffect(() => {
    api
      .dataSources()
      .then((result) => {
        setSources(result.sources);
        setSourceId((current) => current || result.sources[0]?.id || "");
      })
      .catch((err: unknown) => setError(err instanceof Error ? err.message : "Data sources failed"));
  }, []);

  const loadSchema = async (id: string) => {
    if (!id) return;
    setLoading(true);
    setError(null);
    try {
      const result = await api.schema(id);
      setSchema(result);
      setSelected((current) => {
        if (current && result.tables.some((table) => `${table.schema}.${table.name}` === current)) {
          return current;
        }
        return result.tables[0] ? `${result.tables[0].schema}.${result.tables[0].name}` : null;
      });
    } catch (err) {
      setSchema(null);
      setError(err instanceof Error ? err.message : "Could not load the schema");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadSchema(sourceId);
  }, [sourceId]);

  const refresh = async () => {
    if (!sourceId) return;
    setRefreshing(true);
    try {
      await api.refreshSchema(sourceId);
      await loadSchema(sourceId);
      notify("Schema cache refreshed.", "success");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Schema refresh failed");
    } finally {
      setRefreshing(false);
    }
  };

  const filteredTables = useMemo(() => {
    const list = schema?.tables ?? [];
    const term = query.trim().toLowerCase();
    if (!term) return list;
    return list.filter(
      (table) =>
        table.name.toLowerCase().includes(term) ||
        table.schema.toLowerCase().includes(term) ||
        table.columns.some(
          (column) =>
            column.name.toLowerCase().includes(term) ||
            column.type.toLowerCase().includes(term),
        ),
    );
  }, [schema?.tables, query]);

  const grouped = useMemo(() => {
    const map = new Map<string, TableInfo[]>();
    for (const table of filteredTables) {
      const list = map.get(table.schema) ?? [];
      list.push(table);
      map.set(table.schema, list);
    }
    return [...map.entries()].sort((a, b) => a[0].localeCompare(b[0]));
  }, [filteredTables]);

  const selectedTable =
    schema?.tables.find((table) => `${table.schema}.${table.name}` === selected) ?? null;

  const allRelationships = schema?.relationships ?? [];

  const openInQuery = (table: TableInfo) => {
    const columnList = table.columns.map((column) => `  "${column.name}"`).join(",\n");
    navigate("/query", {
      state: {
        sql: `SELECT\n${columnList}\nFROM ${table.schema}.${table.name}\nLIMIT 50;`,
        dataSourceId: sourceId,
      },
    });
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-accent-600">
            Data model
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900">
            Schema explorer
          </h1>
          <p className="mt-1.5 max-w-2xl text-sm leading-relaxed text-slate-500">
            The effective schema for your role. Tables, masked views, foreign tables and
            relationships are discovered from PostgreSQL on refresh.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Select
            value={sourceId}
            onChange={(event) => setSourceId(event.target.value)}
            className="w-[220px]"
          >
            {sources.length === 0 ? <option value="">No data source</option> : null}
            {sources.map((source) => (
              <option key={source.id} value={source.id}>
                {source.name}
              </option>
            ))}
          </Select>
          {user?.role === "admin" ? (
            <Button variant="secondary" onClick={() => void refresh()} loading={refreshing}>
              <RefreshCw className="h-4 w-4" />
              Refresh cache
            </Button>
          ) : null}
        </div>
      </div>

      {error ? <InlineAlert variant="danger">{error}</InlineAlert> : null}

      <div className="grid gap-5 xl:grid-cols-[320px_minmax(0,1fr)]">
        <Card className="sticky top-24 flex max-h-[calc(100vh-8rem)] flex-col overflow-hidden">
          <div className="border-b border-slate-100 p-3">
            <div className="flex items-center justify-between">
              <p className="flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                <Database className="h-3.5 w-3.5 text-accent-600" />
                Tables
                <span className="text-[10px] font-normal text-slate-400">
                  ({filteredTables.length})
                </span>
              </p>
              {loading ? <Spinner className="h-3.5 w-3.5" /> : null}
            </div>
            <div className="relative mt-2">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
              <Input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Search tables or columns…"
                className="h-8 pl-8 text-xs"
              />
            </div>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto p-2">
            {loading ? (
              <div className="flex items-center justify-center py-10">
                <Spinner />
              </div>
            ) : grouped.length === 0 ? (
              <EmptyState
                icon={<Database className="h-5 w-5" />}
                title="No tables"
                description="No tables are visible for this role."
                className="m-2 border-0 bg-transparent"
              />
            ) : (
              <div className="space-y-4">
                {grouped.map(([schemaName, tables]) => (
                  <div key={schemaName}>
                    <p className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-400">
                      {schemaName}
                    </p>
                    <div className="space-y-1">
                      {tables.map((table) => {
                        const key = `${table.schema}.${table.name}`;
                        const active = key === selected;
                        return (
                          <button
                            key={key}
                            onClick={() => setSelected(key)}
                            className={cn(
                              "flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left transition",
                              active
                                ? "bg-accent-50 text-accent-700 ring-1 ring-inset ring-accent-100"
                                : "text-slate-600 hover:bg-slate-50",
                            )}
                          >
                            {tableIcon(table.kind)}
                            <span className="min-w-0 flex-1 truncate font-mono text-[11px]">
                              {table.name}
                            </span>
                            {table.kind !== "table" ? kindBadge(table.kind) : null}
                            <span className="text-[9px] text-slate-400">
                              {table.columns.length}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
          <div className="border-t border-slate-100 p-3">
            <p className="text-[10px] leading-relaxed text-slate-400">
              {user?.role === "admin"
                ? "Admin bypasses table grants. The validator still enforces read-only SQL."
                : "Column-level grants and masked views are already applied to this list."}
            </p>
          </div>
        </Card>

        <div className="space-y-5">
          {loading ? (
            <Card className="flex items-center justify-center py-24">
              <Spinner />
            </Card>
          ) : selectedTable ? (
            <Card className="overflow-hidden">
              <div className="flex flex-col gap-4 border-b border-slate-100 p-5 sm:flex-row sm:items-start sm:justify-between">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="font-mono text-lg font-semibold text-slate-900">
                      {selectedTable.schema}.{selectedTable.name}
                    </h2>
                    {kindBadge(selectedTable.kind)}
                    {selectedTable.sourceLabel ? (
                      <Badge variant="warning" dot>
                        via {selectedTable.sourceLabel}
                      </Badge>
                    ) : null}
                  </div>
                  <p className="mt-1.5 text-xs text-slate-500">
                    {selectedTable.columns.length} columns ·{" "}
                    {selectedTable.relationships.length} relationship
                    {selectedTable.relationships.length === 1 ? "" : "s"}
                    {selectedTable.kind === "view"
                      ? " · masked / row-filtered view"
                      : selectedTable.kind === "foreign"
                        ? " · cross-database foreign table"
                        : ""}
                  </p>
                </div>
                <Button variant="secondary" size="sm" onClick={() => openInQuery(selectedTable)}>
                  <TerminalSquare className="h-3.5 w-3.5" />
                  Query in workspace
                </Button>
              </div>

              <div className="p-5">
                <div className="mb-2 flex items-center gap-1.5">
                  <Columns3 className="h-3.5 w-3.5 text-slate-400" />
                  <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-400">
                    Columns
                  </p>
                </div>
                <div className="overflow-hidden rounded-xl border border-slate-200">
                  <div className="max-h-[420px] overflow-auto">
                    <table className="min-w-full text-left text-xs">
                      <thead className="sticky top-0 bg-slate-50">
                        <tr>
                          {["Name", "Type", "Nullable", "Key", "References"].map((heading) => (
                            <th
                              key={heading}
                              className="whitespace-nowrap border-b border-slate-200 px-3 py-2 text-[10px] font-semibold uppercase tracking-[0.08em] text-slate-500"
                            >
                              {heading}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {selectedTable.columns.map((column) => (
                          <tr key={column.name} className="hover:bg-slate-50/70">
                            <td className="whitespace-nowrap px-3 py-2 font-mono text-[11px] text-slate-800">
                              {column.name}
                            </td>
                            <td className="whitespace-nowrap px-3 py-2 font-mono text-[10px] text-slate-500">
                              {column.type}
                            </td>
                            <td className="whitespace-nowrap px-3 py-2 text-[11px] text-slate-500">
                              {column.nullable ? "yes" : "no"}
                            </td>
                            <td className="whitespace-nowrap px-3 py-2">
                              {column.primaryKey ? (
                                <Badge variant="accent" className="gap-1">
                                  <KeyRound className="h-2.5 w-2.5" />
                                  PK
                                </Badge>
                              ) : column.foreignKey ? (
                                <Badge variant="neutral" className="gap-1">
                                  <Link2 className="h-2.5 w-2.5" />
                                  FK
                                </Badge>
                              ) : (
                                <span className="text-slate-300">—</span>
                              )}
                            </td>
                            <td className="whitespace-nowrap px-3 py-2 font-mono text-[10px] text-slate-500">
                              {column.foreignKey
                                ? `${column.foreignKey.schema}.${column.foreignKey.table}.${column.foreignKey.column}`
                                : "—"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>

              <div className="border-t border-slate-100 p-5">
                <div className="mb-2 flex items-center gap-1.5">
                  <Network className="h-3.5 w-3.5 text-slate-400" />
                  <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-400">
                    Relationships
                  </p>
                </div>
                {selectedTable.relationships.length === 0 ? (
                  <p className="text-xs text-slate-400">
                    No declared or inferred relationships for this table.
                  </p>
                ) : (
                  <div className="space-y-1.5">
                    {selectedTable.relationships.map((relationship, index) => (
                      <div
                        key={`${relationship.fromColumn}-${relationship.toTable}-${index}`}
                        className="flex flex-wrap items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-[11px]"
                      >
                        <span className="font-mono text-slate-700">
                          {relationship.fromTable}.{relationship.fromColumn}
                        </span>
                        <ArrowRight className="h-3 w-3 text-slate-400" />
                        <span className="font-mono text-slate-700">
                          {relationship.toSchema}.{relationship.toTable}.{relationship.toColumn}
                        </span>
                        <Badge
                          variant={
                            relationship.kind === "cross_database" ? "warning" : "neutral"
                          }
                        >
                          {relationship.kind === "cross_database"
                            ? "cross-database"
                            : "foreign key"}
                        </Badge>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </Card>
          ) : (
            <Card>
              <EmptyState
                icon={<Table2 className="h-5 w-5" />}
                title="Select a table"
                description="Choose a table from the left to inspect columns, keys and relationships."
                className="m-5"
              />
            </Card>
          )}

          <div className="grid gap-5 lg:grid-cols-2">
            <Card className="p-5">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-xs font-semibold text-slate-800">Relationship map</p>
                  <p className="mt-0.5 text-[11px] text-slate-500">
                    Foreign keys and inferred joins across the visible schema.
                  </p>
                </div>
                <Badge variant="outline">{allRelationships.length}</Badge>
              </div>
              <div className="mt-3 max-h-64 space-y-1.5 overflow-y-auto">
                {allRelationships.length === 0 ? (
                  <p className="text-xs text-slate-400">No relationships discovered.</p>
                ) : (
                  allRelationships.slice(0, 30).map((relationship, index) => (
                    <RelationshipRow
                      key={`${relationship.fromSchema}-${relationship.fromTable}-${relationship.fromColumn}-${index}`}
                      relationship={relationship}
                    />
                  ))
                )}
              </div>
            </Card>

            <Card className="p-5">
              <div className="flex items-center gap-2">
                <Network className="h-4 w-4 text-amber-500" />
                <p className="text-xs font-semibold text-slate-800">Cross-database bridge</p>
              </div>
              <p className="mt-2 text-[11px] leading-relaxed text-slate-500">
                The demo warehouse and the <span className="font-mono">analytics</span>{" "}
                database are separate PostgreSQL databases. <span className="font-mono">postgres_fdw</span>{" "}
                exposes <span className="font-mono">analytics.public.campaigns</span> as{" "}
                <span className="font-mono">demo.campaigns_ext</span>, so one SQL query can join
                warehouse orders to campaign spend.
              </p>
              <div className="mt-3 space-y-1.5">
                <div className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 text-[11px]">
                  <span className="font-mono text-slate-700">demo.orders</span>
                  <Badge variant="outline">warehouse</Badge>
                </div>
                <div className="flex items-center justify-center">
                  <ArrowRight className="h-3 w-3 rotate-90 text-slate-300" />
                </div>
                <div className="flex items-center justify-between rounded-lg border border-amber-200 bg-amber-50/60 px-3 py-2 text-[11px]">
                  <span className="font-mono text-amber-800">demo.campaigns_ext</span>
                  <Badge variant="warning">foreign</Badge>
                </div>
                <div className="flex items-center justify-center">
                  <ArrowRight className="h-3 w-3 rotate-90 text-slate-300" />
                </div>
                <div className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 text-[11px]">
                  <span className="font-mono text-slate-700">analytics.public.campaigns</span>
                  <Badge variant="neutral">second database</Badge>
                </div>
              </div>
            </Card>
          </div>

          {schema ? (
            <Card className="p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <p className="text-xs font-semibold text-slate-800">Schema prompt context</p>
                  <p className="mt-0.5 text-[11px] text-slate-500">
                    The exact CREATE TABLE text sent to the local model for this role.
                  </p>
                </div>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={async () => {
                    try {
                      await navigator.clipboard.writeText(schema.schemaText);
                      notify("Schema context copied.", "info");
                    } catch {
                      notify("Clipboard access failed. Copy from the block below.", "error");
                    }
                  }}
                >
                  Copy
                </Button>
              </div>
              <div className="mt-3">
                <CodeBlock code={schema.schemaText} maxHeight="max-h-72" />
              </div>
            </Card>
          ) : null}
        </div>
      </div>
    </div>
  );
}

function RelationshipRow({ relationship }: { relationship: Relationship }) {
  return (
    <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1.5 text-[10px]">
      <span className="font-mono text-slate-700">
        {relationship.fromSchema}.{relationship.fromTable}.{relationship.fromColumn}
      </span>
      <ArrowRight className="h-2.5 w-2.5 text-slate-400" />
      <span className="font-mono text-slate-700">
        {relationship.toSchema}.{relationship.toTable}.{relationship.toColumn}
      </span>
      {relationship.kind === "cross_database" ? (
        <Badge variant="warning" className="ml-auto px-1.5 py-0 text-[9px]">
          cross-db
        </Badge>
      ) : null}
    </div>
  );
}

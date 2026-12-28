"""Genera dashboard_data.json y dashboard_cursos.json desde MongoDB (14 colecciones).

Lo ejecuta GitHub Actions una vez al día. Lee la conexión de la variable MONGO_URI.
Si algo llega vacío o el volumen cae más de 50%, termina con error y no toca los JSON.
"""
import os, json, ast, re, warnings
from collections import defaultdict
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from pymongo import MongoClient

warnings.filterwarnings("ignore", category=FutureWarning)

def _activo(nombre):
    return os.environ.get(nombre, "").strip().lower() == "true"

OUTPUT_JSON        = "dashboard_data.json"
OUTPUT_JSON_CURSOS = "dashboard_cursos.json"
DB_NAME = "laboral-ai-dev"

USAR_EMPRESA_EXTERNA = True                          # nombre externo en ofertas externas
EXCLUIR_ELIMINADAS   = _activo("EXCLUIR_ELIMINADAS")  # ignora postulaciones con isDeleted=True

# Nombres y correos solo se incluyen si lo pides Y el repositorio es privado
INCLUIR_DATOS_PERSONALES = _activo("INCLUIR_DATOS_PERSONALES") and _activo("REPO_PRIVADO")

# 1. EXTRACCIÓN: 14 colecciones, solo los campos necesarios
COLECCIONES = {
    # dashboard_data.json
    "applications":       ["job", "user", "fullName", "candidateEmail", "applicationStatus", "createdAt", "isDeleted"],
    "companies":          ["name"],
    "users":              ["email", "firstName", "lastName"],
    "cvs_education":      ["id_cvs", "id_education"],
    "educations":         ["school", "degree"],
    "cvs_workExperience": ["id_cvs", "id_workExperience"],
    "workexperiences":    ["company", "position"],
    # los dos JSON
    "jobs":               ["companyId", "companyName", "externalCompanyName", "title", "department", "roleDescription",
                           "requirements", "modality", "geographicDepartment", "status", "createdAt", "isExternalOffer"],
    "cvs":                ["user", "isMain"],
    "cvs_skills":         ["id_cvs", "id_skills"],
    "skills":             ["name", "type"],
    # dashboard_cursos.json
    "courses":            ["title", "description", "keywords", "isActive", "type", "level"],
    "courseenrollments":  ["user"],
    "languages":          ["user", "language", "level"],
}
CAMPOS_JSON  = {"requirements", "keywords"}      # listas: se conservan como listas
CAMPOS_FECHA = {"createdAt"}
CAMPOS_BOOL  = {"isDeleted", "isExternalOffer", "isMain", "isActive"}

def a_dataframe(docs, campos):
    df = pd.DataFrame(docs).reindex(columns=["_id"] + campos)
    for c in df.columns:
        if c in CAMPOS_JSON:
            df[c] = df[c].apply(lambda v: v if isinstance(v, (list, dict, str)) else None)
        elif c in CAMPOS_FECHA:
            df[c] = pd.to_datetime(df[c], errors="coerce", utc=True)
        elif c in CAMPOS_BOOL:
            df[c] = df[c].apply(lambda v: v is True)
        else:
            df[c] = df[c].apply(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)).astype(object)
    return df

client = MongoClient(os.environ["MONGO_URI"], serverSelectionTimeoutMS=20000)
db = client[DB_NAME]
TABLAS = {}
for col, campos in COLECCIONES.items():
    docs = list(db[col].find({}, {c: 1 for c in campos}))
    if not docs:
        raise SystemExit(f"ERROR: '{col}' llegó vacía. No se actualizan los JSON.")
    TABLAS[col] = a_dataframe(docs, campos)
    print(f"  {col:20s} {len(docs):>7,} filas x {len(campos)} campos")
client.close()

# 2. CARGA, LIMPIEZA Y TABLA MAESTRA
def cargar(nombre):
    return TABLAS[nombre]

df_apps, df_jobs, df_comps, df_users = map(cargar, ["applications", "jobs", "companies", "users"])
df_cvs, df_cvs_sk, df_cvs_edu, df_cvs_wk = map(cargar, ["cvs", "cvs_skills", "cvs_education", "cvs_workExperience"])
df_skills, df_edu, df_wk = map(cargar, ["skills", "educations", "workexperiences"])
df_courses, df_enroll, df_lang = map(cargar, ["courses", "courseenrollments", "languages"])

n_eliminadas = int(df_apps["isDeleted"].sum())
if EXCLUIR_ELIMINADAS:
    df_apps = df_apps[~df_apps["isDeleted"]].reset_index(drop=True)

def limpiar_id(val):
    if val is None: return ""
    try:
        if pd.isna(val): return ""
    except (ValueError, TypeError):
        pass
    if isinstance(val, dict):
        return str(val.get("$oid") or val.get("_id") or "")
    s = str(val).strip()
    if s.startswith("{"):
        try:
            d = ast.literal_eval(s)
            return str(d.get("$oid") or d.get("_id") or "")
        except Exception:
            pass
    return "" if s in ("None", "nan", "NaN", "NaT", "<NA>") else s

def limpiar_modalidad(v):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "Sin especificar"
    s = str(v).strip().lower()
    if "hibrid" in s or "híbrid" in s: return "Híbrido"
    if "remoto" in s: return "Remoto"
    if "presencial" in s: return "Presencial"
    return "Sin especificar"

def limpiar_region(v):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "Sin especificar"
    s = str(v).strip()
    if s in ("", "{}", "nan", "None", "NaN"): return "Sin especificar"
    return "Lima" if "lima" in s.lower() else s.title()

def limpiar_estado(v):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "Sin dato"
    s = str(v).strip()
    if s in ("", "nan", "None", "NaN"): return "Sin dato"
    return s.replace("_", " ").title()

n_apps = len(df_apps)

# ── 4.1 IDs ──
df_jobs["_id_clean"]       = df_jobs["_id"].apply(limpiar_id)
df_jobs["companyId_clean"] = df_jobs.get("companyId", pd.Series(dtype=object)).apply(limpiar_id)

df_apps["_id_clean"]       = df_apps["_id"].apply(limpiar_id)
df_apps["job_clean"]       = df_apps.get("job", pd.Series(dtype=object)).apply(limpiar_id)
df_apps["user_clean"]      = df_apps.get("user", pd.Series(dtype=object)).apply(limpiar_id)

df_users["_id_clean"] = df_users["_id"].apply(limpiar_id)
df_comps["_id_clean"] = df_comps["_id"].apply(limpiar_id)
df_cvs["_id_clean"]   = df_cvs["_id"].apply(limpiar_id)
df_cvs["user_clean"]  = df_cvs.get("user", pd.Series(dtype=object)).apply(limpiar_id)

# ── 4.2 Jobs enriquecido ──
df_jobs["isExternalOffer"] = df_jobs.get("isExternalOffer", pd.Series(False)).fillna(False).astype(bool)
df_jobs["tipo_oferta"] = np.where(df_jobs["isExternalOffer"], "Externa", "Interna")

# Empresa: companyName con fallback a companies.name
df_jobs = df_jobs.merge(
    df_comps[["_id_clean", "name"]].rename(columns={"_id_clean":"_comp_id","name":"_comp_name"}),
    left_on="companyId_clean", right_on="_comp_id", how="left"
)
def _con_texto(serie):
    s = serie.astype(object)
    return s.where(s.notna() & s.astype(str).str.strip().ne(""), None)

empresa = _con_texto(df_jobs["companyName"]).combine_first(_con_texto(df_jobs["_comp_name"]))
if USAR_EMPRESA_EXTERNA:
    empresa = empresa.combine_first(_con_texto(df_jobs["externalCompanyName"]))
df_jobs["empresa_final"] = empresa.fillna("Empresa no disponible")

# Área profesional
def clasificar_area(row):
    texto = f"{row.get('title','')} {row.get('department','')} {row.get('roleDescription','')}".lower()
    reglas = [
        ("Marketing y Comunicación", ["marketing","contenido","publicidad","branding","community","redes sociales","audiovisual","diseño gráfico","creativ"]),
        ("Comercial y Ventas",       ["comercial","ventas","vendedor","b2b","ejecutivo de cuentas","desarrollo de negocios","sales"]),
        ("Administración y Finanzas",["administra","contab","financ","tesorería","auditoría","facturación","cobranzas"]),
        ("Recursos Humanos",         ["recursos humanos","rrhh","reclutamiento","talento","selección de personal","capacitación"]),
        ("Tecnología y Sistemas",    ["desarrollador","developer","software","frontend","backend","full stack","data","sistemas","informátic","qa ","devops","cloud"]),
        ("Logística y Transporte",   ["logíst","almacén","distribu","transporte","supply chain","inventario"]),
        ("Mantenimiento y Producción",["mantenim","reparac","mecánic","electric","operario","producción","manufactura","planta"]),
        ("Minería y Energía",        ["miner","petról","energía","gas","hidrocarbur","eléctric"]),
        ("Educación",                ["docente","profesor","educación","tutor","académic"]),
        ("Salud",                    ["salud","médic","enfermer","clínic","farmac","veterinar"]),
        ("Legal",                    ["legal","abogad","jurídic","derecho"]),
    ]
    for area, palabras in reglas:
        if any(p in texto for p in palabras):
            return area
    return "Otros"

df_jobs["area_profesional"] = df_jobs.apply(clasificar_area, axis=1)

# Herramientas
HERRAMIENTAS = {
    "Excel": r"\bexcel\b", "Power BI": r"\bpower\s*bi\b", "SQL": r"\bsql\b",
    "Python": r"\bpython\b", "SAP": r"\bsap\b", "Canva": r"\bcanva\b",
    "Photoshop": r"\bphotoshop\b", "Illustrator": r"\billustrator\b",
    "Word": r"\bword\b", "PowerPoint": r"\bpowerpoint\b|\bpower\s*point\b",
    "Office": r"\bmicrosoft\s*office\b|\bms\s*office\b",
    "Java": r"\bjava\b", "JavaScript": r"\bjavascript\b", "HTML": r"\bhtml\b",
    "CSS": r"\bcss\b", "React": r"\breact\b", "Node.js": r"\bnode\.?js\b",
    "Tableau": r"\btableau\b", "Google Analytics": r"\bgoogle\s*analytics\b",
    "Meta Ads": r"\bmeta\s*ads\b|\bfacebook\s*ads\b", "Google Ads": r"\bgoogle\s*ads\b|\badwords\b",
    "AutoCAD": r"\bautocad\b", "SolidWorks": r"\bsolidworks\b",
    "Figma": r"\bfigma\b", "Jira": r"\bjira\b", "Git": r"\bgit\b",
    "Docker": r"\bdocker\b", "AWS": r"\baws\b", "Azure": r"\bazure\b",
    "Power Query": r"\bpower\s+query\b", "HubSpot": r"\bhubspot\b",
    "Salesforce": r"\bsalesforce\b", "Notion": r"\bnotion\b", "Slack": r"\bslack\b",
}

def _req_a_texto(req):
    if req is None: return ""
    if hasattr(req, "tolist"): req = req.tolist()
    if isinstance(req, str): return req
    if isinstance(req, (list, tuple)):
        return " ".join(str(r.get("text","")) if isinstance(r, dict) else str(r) for r in req)
    if isinstance(req, dict): return str(req.get("text",""))
    return str(req)

def extraer_herramientas(req):
    texto = _req_a_texto(req).lower()
    if not texto: return []
    return [n for n, p in HERRAMIENTAS.items() if re.search(p, texto, re.IGNORECASE)]

df_jobs["herramientas"]   = df_jobs["requirements"].apply(extraer_herramientas)
df_jobs["n_herramientas"] = df_jobs["herramientas"].apply(len)

df_jobs["modalidad_final"]   = df_jobs["modality"].apply(limpiar_modalidad)
df_jobs["region_final"]      = df_jobs.get("geographicDepartment", pd.Series(dtype=object)).apply(limpiar_region)
df_jobs["fecha_creacion_dt"] = pd.to_datetime(df_jobs.get("createdAt"), errors="coerce", utc=True)

# ── 4.3 Apps enriquecido ──
cols_jobs = ["_id_clean", "title", "empresa_final", "area_profesional",
             "modalidad_final", "region_final", "tipo_oferta", "isExternalOffer"]
df_apps_jobs = df_apps.merge(
    df_jobs[cols_jobs], left_on="job_clean", right_on="_id_clean",
    how="left", suffixes=("", "_job")
)

# Users → nombre/email
user_info = df_users[["_id_clean", "email", "firstName", "lastName"]].copy()
df_apps_jobs = df_apps_jobs.merge(
    user_info, left_on="user_clean", right_on="_id_clean",
    how="left", suffixes=("", "_user")
)

nombre_user = (df_apps_jobs["firstName"].fillna("") + " " + df_apps_jobs["lastName"].fillna("")).str.strip()
df_apps_jobs["nombre_final"] = (
    df_apps_jobs["fullName"].where(df_apps_jobs["fullName"].astype(str).str.strip().ne(""), nombre_user)
    .fillna("Sin nombre").replace({"nan": "Sin nombre"})
)

email_cand = df_apps_jobs.get("candidateEmail", pd.Series(dtype=object)).astype(str)
mask_bad = email_cand.eq("") | email_cand.eq("nan") | ~email_cand.str.contains("@", na=False)
df_apps_jobs["email_final"] = email_cand.where(~mask_bad, df_apps_jobs.get("email", pd.Series(dtype=object)))
df_apps_jobs["email_final"] = df_apps_jobs["email_final"].fillna("Sin correo")

df_apps_jobs["estado_final"]         = df_apps_jobs.get("applicationStatus", pd.Series(dtype=object)).apply(limpiar_estado)
df_apps_jobs["fecha_postulacion_dt"] = pd.to_datetime(df_apps_jobs.get("createdAt"), errors="coerce", utc=True)

# ── 4.4 Perfil candidato (PUENTE) ──
df_cvs["isMain"] = df_cvs.get("isMain", pd.Series(False)).fillna(False).astype(bool)
df_cvs_main = df_cvs.sort_values("isMain", ascending=False, kind="stable").drop_duplicates("user_clean", keep="first")

# Skills (puente cvs_skills → skills)
df_cvs_sk["cv_clean"]  = df_cvs_sk["id_cvs"].apply(limpiar_id)
df_cvs_sk["sk_clean"]  = df_cvs_sk["id_skills"].apply(limpiar_id)
df_skills["_id_clean"] = df_skills["_id"].apply(limpiar_id)

sk = (df_cvs_sk
      .merge(df_cvs_main[["_id_clean", "user_clean"]], left_on="cv_clean", right_on="_id_clean", how="inner")
      .merge(df_skills[["_id_clean", "name", "type"]], left_on="sk_clean", right_on="_id_clean",
             how="left", suffixes=("", "_sk")))
sk = sk.rename(columns={"name": "skill", "type": "tipo_skill"})

# Educación (puente)
df_cvs_edu["cv_clean"]  = df_cvs_edu["id_cvs"].apply(limpiar_id)
df_cvs_edu["edu_clean"] = df_cvs_edu["id_education"].apply(limpiar_id)
df_edu["_id_clean"]     = df_edu["_id"].apply(limpiar_id)

edu = (df_cvs_edu
       .merge(df_cvs_main[["_id_clean", "user_clean"]], left_on="cv_clean", right_on="_id_clean", how="inner")
       .merge(df_edu[["_id_clean", "school", "degree"]], left_on="edu_clean", right_on="_id_clean",
              how="left", suffixes=("", "_edu")))
edu = edu.rename(columns={"school": "institucion", "degree": "carrera"})

# Experiencia (puente)
df_cvs_wk["cv_clean"] = df_cvs_wk["id_cvs"].apply(limpiar_id)
df_cvs_wk["wk_clean"] = df_cvs_wk["id_workExperience"].apply(limpiar_id)
df_wk["_id_clean"]    = df_wk["_id"].apply(limpiar_id)

wk = (df_cvs_wk
      .merge(df_cvs_main[["_id_clean", "user_clean"]], left_on="cv_clean", right_on="_id_clean", how="inner")
      .merge(df_wk[["_id_clean", "company", "position"]], left_on="wk_clean", right_on="_id_clean",
             how="left", suffixes=("", "_wk")))
wk = wk.rename(columns={"company": "empresa_exp", "position": "puesto_exp"})


print(f"Postulaciones: {len(df_apps_jobs):,} | Ofertas: {len(df_jobs):,} | Skills de CV: {len(sk):,}")
print(f"Postulaciones marcadas como eliminadas: {n_eliminadas:,} ({'excluidas' if EXCLUIR_ELIMINADAS else 'incluidas'})")
print(f"Ofertas sin empresa: {(df_jobs['empresa_final'] == 'Empresa no disponible').sum():,}")

# 3. ARMAR dashboard_data.json
def sanitizar(obj):
    if isinstance(obj, np.ndarray):  return sanitizar(obj.tolist())
    if isinstance(obj, dict): return {k: sanitizar(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [sanitizar(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, datetime)): return obj.isoformat()
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating): return float(obj) if not np.isnan(obj) else None
    if isinstance(obj, np.bool_):    return bool(obj)
    if obj is pd.NaT: return None
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)): return None
    try:
        if pd.isna(obj): return None
    except (ValueError, TypeError):
        pass
    return obj

def top_n(series, n=10, excluir_vacios=True):
    s = series.dropna().astype(str)
    if excluir_vacios:
        s = s[~s.isin(["", "nan", "None", "Sin especificar", "Sin dato", "NaN", "<NA>"])]
    return [{"valor": str(k), "count": int(v)} for k, v in s.value_counts().head(n).items()]

def top_n_mes(fechas, label="count"):
    s = pd.to_datetime(fechas, errors="coerce", utc=True).dropna()
    if len(s) == 0: return []
    meses = s.dt.strftime("%Y-%m").value_counts().sort_index()
    return [{"mes": str(k), label: int(v)} for k, v in meses.items()]

# ── KPIs OFERTAS (universo capturado) ──
kpi_ofertas = {
    "total":            int(len(df_jobs)),
    "abiertas":         int((df_jobs["status"] == "OPEN").sum()),
    "cerradas":         int((df_jobs["status"] == "CLOSED").sum()),
    "internas":         int((df_jobs["tipo_oferta"] == "Interna").sum()),
    "externas":         int((df_jobs["tipo_oferta"] == "Externa").sum()),
    "con_herramientas": int((df_jobs["n_herramientas"] > 0).sum()),
}

# ── KPIs POSTULACIONES (universo real) ──
kpi_post = {
    "total":         int(len(df_apps_jobs)),
    "a_internas":    int((df_apps_jobs["tipo_oferta"] == "Interna").sum()),
    "a_externas":    int((df_apps_jobs["tipo_oferta"] == "Externa").sum()),
    "con_perfil":    int(df_apps_jobs["user_clean"].ne("").sum()),
    "seleccionados": int(df_apps_jobs["estado_final"].str.contains("Seleccionado|Aceptado", na=False, regex=True).sum()),
    "en_revision":   int(df_apps_jobs["estado_final"].str.contains("Revision|Entrevista", na=False, regex=True).sum()),
    "descartados":   int(df_apps_jobs["estado_final"].str.contains("Descartado|Retirado", na=False, regex=True).sum()),
}

# ── MERCADO ──
mercado = {
    "por_modalidad":    top_n(df_jobs["modalidad_final"], n=5, excluir_vacios=False),
    "por_area":         top_n(df_jobs["area_profesional"], n=10, excluir_vacios=False),
    "por_region":       top_n(df_jobs["region_final"], n=10),
    "por_tipo":         top_n(df_jobs["tipo_oferta"], n=2, excluir_vacios=False),
    "herramientas_top": top_n(pd.Series([h for lista in df_jobs["herramientas"] for h in lista]),
                              n=10, excluir_vacios=False),
    "ofertas_por_mes":  top_n_mes(df_jobs["fecha_creacion_dt"], "count"),
    # Vista POSTULACIONES (para toggle)
    "postulaciones_por_modalidad": top_n(df_apps_jobs["modalidad_final"], n=5, excluir_vacios=False),
    "postulaciones_por_area":      top_n(df_apps_jobs["area_profesional"], n=10, excluir_vacios=False),
    "postulaciones_por_region":    top_n(df_apps_jobs["region_final"], n=10),
}

# ── COMPORTAMIENTO ──
comportamiento = {
    "postulaciones_por_mes":  top_n_mes(df_apps_jobs["fecha_postulacion_dt"], "count"),
    "top_puestos_postulados": top_n(df_apps_jobs["title"], n=10),
    "por_estado":             top_n(df_apps_jobs["estado_final"], n=10, excluir_vacios=False),
}

# ── PERFIL CANDIDATO ──
perfil = {
    "skills_top":               top_n(sk["skill"], n=15),
    "carreras_top":             top_n(edu["carrera"], n=10),
    "instituciones_top":        top_n(edu["institucion"], n=10),
    "empresas_experiencia_top": top_n(wk["empresa_exp"], n=10),
}

# ── Detalle ofertas ──
def preparar_ofertas(df_j):
    out = df_j[["_id_clean","empresa_final","title","area_profesional",
                "modalidad_final","region_final","status",
                "fecha_creacion_dt","n_herramientas","tipo_oferta"]].copy()
    out = out.rename(columns={
        "_id_clean":"id","empresa_final":"empresa","title":"puesto",
        "area_profesional":"area","modalidad_final":"modalidad",
        "region_final":"region","status":"estado",
        "fecha_creacion_dt":"fecha_creacion"
    })
    out["fecha_creacion"] = pd.to_datetime(out["fecha_creacion"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d").fillna("Sin fecha")
    out["puesto"]  = out["puesto"].fillna("Puesto no disponible")
    out["empresa"] = out["empresa"].fillna("Empresa no disponible")
    out["region"]  = out["region"].fillna("Sin especificar")
    out["estado"]  = out["estado"].fillna("Sin estado")
    return out

df_det_ofertas = preparar_ofertas(df_jobs)

# ── Detalle postulaciones ──
df_det_post = df_apps_jobs[[
    "fecha_postulacion_dt","nombre_final","email_final","title",
    "empresa_final","area_profesional","modalidad_final","region_final",
    "estado_final","tipo_oferta"
]].copy().rename(columns={
    "fecha_postulacion_dt":"fecha_postulacion","nombre_final":"nombre",
    "email_final":"email","title":"puesto","empresa_final":"empresa",
    "area_profesional":"area","modalidad_final":"modalidad",
    "region_final":"region","estado_final":"estado"
})
df_det_post["fecha_postulacion"] = pd.to_datetime(df_det_post["fecha_postulacion"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d %H:%M").fillna("Sin fecha")
df_det_post["nombre"]  = df_det_post["nombre"].fillna("Sin nombre")
df_det_post["email"]   = df_det_post["email"].fillna("Sin correo")
df_det_post["puesto"]  = df_det_post["puesto"].fillna("Puesto no especificado")
df_det_post["empresa"] = df_det_post["empresa"].fillna("Empresa no disponible")
df_det_post["area"]    = df_det_post["area"].fillna("Otros")
df_det_post["region"]  = df_det_post["region"].fillna("Sin especificar")
df_det_post["tipo_oferta"] = df_det_post["tipo_oferta"].fillna("Interna")

# ── Payload ──
payload_data = {
    "meta": {
        "fecha_generacion":    datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "total_ofertas":       kpi_ofertas["total"],
        "total_postulaciones": kpi_post["total"],
        "nota": "Ofertas capturadas = catálogo completo (incluye scraping externo). Postulaciones reales = aplicaciones registradas en la plataforma.",
    },
    "kpis": {
        # Compatibilidad con HTML actual
        "total_ofertas":            kpi_ofertas["total"],
        "ofertas_abiertas":         kpi_ofertas["abiertas"],
        "ofertas_cerradas":         kpi_ofertas["cerradas"],
        "ofertas_internas":         kpi_ofertas["internas"],
        "ofertas_externas":         kpi_ofertas["externas"],
        "total_postulaciones":      kpi_post["total"],
        "ofertas_con_herramientas": kpi_ofertas["con_herramientas"],
        # Universos separados (para toggle)
        "universo_ofertas":         kpi_ofertas,
        "universo_postulaciones":   kpi_post,
    },
    "mercado":          mercado,
    "comportamiento":   comportamiento,
    "perfil_candidato": perfil,
    "detalle": {
        "ofertas":       sanitizar(df_det_ofertas.replace({np.nan: None}).to_dict(orient="records")),
        "postulaciones": sanitizar(df_det_post.replace({np.nan: None}).to_dict(orient="records")),
    },
}

payload_data = sanitizar(payload_data)
print("dashboard_data armado")

# 4. OFERTA DE SKILLS (CVs) Y DEMANDA (requisitos de ofertas)
# ── Catálogo canónico HARD ──
HARD_CATALOGO = {
    "Excel":             r"\b(excel|microsoft excel|ms excel)\b",
    "Power BI":          r"\bpower\s*bi\b",
    "Power Query":       r"\bpower\s+query\b",
    "SQL":               r"\b(sql|sql server|mysql|postgresql|postgres)\b",
    "Python":            r"\bpython\b",
    "Java":              r"\bjava\b(?!script)",
    "JavaScript":        r"\b(javascript|node\.?js|nodejs)\b",
    "HTML":              r"\bhtml\b",
    "CSS":               r"\bcss\b",
    "React":             r"\breact\b",
    "Git":               r"\b(git|github|gitlab)\b",
    "Docker":            r"\bdocker\b",
    "AWS":               r"\b(aws|amazon web services)\b",
    "Azure":             r"\bazure\b",
    "SAP":               r"\bsap\b",
    "Office":            r"\b(microsoft office|ms office|office 365|google workspace)\b",
    "Word":              r"\bword\b",
    "PowerPoint":        r"\b(powerpoint|power point)\b",
    "Canva":             r"\bcanva\b",
    "Photoshop":         r"\b(photoshop|adobe photoshop)\b",
    "Illustrator":       r"\b(illustrator|adobe illustrator)\b",
    "Figma":             r"\bfigma\b",
    "AutoCAD":           r"\bautocad\b",
    "SolidWorks":        r"\bsolidworks\b",
    "Revit":             r"\brevit\b",
    "Google Analytics":  r"\bgoogle\s*analytics\b",
    "Meta Ads":          r"\b(meta\s*ads|facebook\s*ads|meta business|business manager|creator studio)\b",
    "Google Ads":        r"\b(google\s*ads|adwords)\b",
    "CRM":               r"\bcrm\b",
    "HubSpot":           r"\bhubspot\b",
    "Salesforce":        r"\bsalesforce\b",
    "Jira":              r"\bjira\b",
    "Notion":            r"\bnotion\b",
    "Slack":             r"\bslack\b",
    "Tableau":           r"\btableau\b",
    "SEO":               r"\bseo\b",
    "A/B testing":       r"\ba/?b\s*testing\b",
    "Analítica digital": r"\b(analítica digital|analitica digital|analytics)\b",
    "C++":               r"\bc\+\+\b",
    "C#":                r"\bc#\b",
    "PHP":               r"\bphp\b",
    "CapCut":            r"\bcapcut\b",
    "Tablas dinámicas":  r"\btablas\s+dinámicas\b",
    "ArcGIS":            r"\barcgis\b",
    "Spring Boot":       r"\bspring\s*boot\b",
    "Desarrollo ágil":   r"\b(desarrollo ágil|metodologías ágiles|scrum|kanban|flujos end to end)\b",
    # ── Enriquecidos para mapear cursos existentes ──
    "LinkedIn":             r"\blinkedin\b",
    "Marca Personal":       r"\bmarca\s+personal\b",
    "Marketing Digital":    r"\b(marketing\s+digital|marketing|branding)\b",
    "Ventas":               r"\b(ventas|gestión comercial|sales)\b",
    "Innovación":           r"\binnovación\b",
    "Google Workspace":     r"\b(google\s+workspace|gmail|google\s+calendar)\b",
    "Gestión de Proyectos": r"\b(gestión\s+de\s+proyectos|project\s+management)\b",
    "IA aplicada":          r"\b(inteligencia\s+artificial|ia\s+aplicada|prompting)\b",
}

# ── Catálogo canónico SOFT ──
SOFT_CATALOGO = {
    "Trabajo en equipo":        r"\b(trabajo en equipo|teamwork|colaborativo|colaboración)\b",
    "Compromiso":               r"\bcompromiso\b",
    "Adaptabilidad":            r"\badaptabilidad\b",
    "Liderazgo":                r"\bliderazgo\b",
    "Ética":                    r"\bética\b",
    "Comunicación efectiva":    r"\b(comunicación efectiva|comunicación clara|effective communication|comunicación asertiva|comunicar|comunicación)\b",
    "Orientación a resultados": r"\b(orientación a (los )?resultados|results orientation)\b",
    "Proactividad":             r"\b(proactividad|proactivo|actitud proactiva)\b",
    "Responsabilidad":          r"\bresponsabilidad\b",
    "Resolución de problemas":  r"\b(resolución de problemas|problem solving)\b",
    "Orientación al cliente":   r"\b(orientación al cliente|atención al cliente)\b",
    "Creatividad":              r"\bcreatividad\b",
    "Organización":             r"\b(organización|planificación|gestión del tiempo)\b",
    "Pensamiento crítico":      r"\bpensamiento\s+crítico\b",
    "Pensamiento analítico":    r"\b(pensamiento analítico|analítico|capacidad de análisis)\b",
    "Resiliencia":              r"\bresiliencia\b",
    "Atención al detalle":      r"\batención al detalle\b",
    "Redacción":                r"\b(redacción|redactar|escritura)\b",
    "Negociación":              r"\bnegociación\b",
    "Innovación":               r"\binnovación\b",
    "Empatía":                  r"\bempatía\b",
    "Escucha activa":           r"\bescucha\s+activa\b",
    "Calidad del trabajo":      r"\bcalidad del trabajo\b",
    "Storytelling":             r"\bstorytelling\b",
    # ── Enriquecidos para mapear cursos existentes ──
    "Networking":               r"\bnetworking\b",
    "Productividad":            r"\bproductividad\b",
    "Presentaciones":           r"\bpresentaciones\b",
    "Persuasión":               r"\b(persuasión|persuadir)\b",
}

# ── Catálogo de idiomas ──
IDIOMAS_CATALOGO = {
    "Inglés":    r"\b(inglés|ingles|english)\b",
    "Portugués": r"\b(portugués|portugues|portuguese)\b",
    "Francés":   r"\b(francés|frances|french)\b",
    "Alemán":    r"\b(alemán|aleman|german)\b",
    "Chino":     r"\b(chino|chinese|mandarín)\b",
    "Italiano":  r"\b(italiano|italian)\b",
    "Japonés":   r"\b(japonés|japones|japanese)\b",
}

TODOS_PATRONES = {**HARD_CATALOGO, **SOFT_CATALOGO, **IDIOMAS_CATALOGO}

# ═══════════════════════════════════════════════════════════════════
# OFERTA: skills de practicantes (puente cvs_skills + idiomas con nivel)
# ═══════════════════════════════════════════════════════════════════

# 1) Hard + soft desde el puente cvs_skills
def mapear_canonico(nombre):
    s = str(nombre).lower().strip()
    for canon, patron in {**HARD_CATALOGO, **SOFT_CATALOGO}.items():
        if re.search(patron, s, re.IGNORECASE):
            return canon
    return None

sk["skill_canon"] = sk["skill"].apply(mapear_canonico)

sk_validas = sk.dropna(subset=["skill_canon"])
oferta_skills = (sk_validas
                 .drop_duplicates(["user_clean", "skill_canon"])
                 .groupby("skill_canon")["user_clean"].nunique()
                 .to_dict())

# 2) Idiomas: SOLO si tienen nivel Intermediate+ (evita el ruido de menciones sueltas)
df_lang["user_clean"] = df_lang["user"].apply(limpiar_id)
df_lang["lang_norm"]  = df_lang["language"].astype(str).str.strip().str.lower()

LANG_MAP = {
    "en": "Inglés", "english": "Inglés", "inglés": "Inglés", "ingles": "Inglés",
    "es": "Español", "spanish": "Español", "español": "Español",
    "pt": "Portugués", "portuguese": "Portugués", "portugués": "Portugués",
    "fr": "Francés", "french": "Francés", "francés": "Francés",
    "de": "Alemán", "german": "Alemán",
    "zh": "Chino", "chinese": "Chino", "mandarin": "Chino",
    "it": "Italiano", "italian": "Italiano",
    "ja": "Japonés", "japanese": "Japonés",
    "quechua": "Quechua",
}
df_lang["lang_canon"] = df_lang["lang_norm"].map(LANG_MAP)

NIVELES_VALIDOS = {"Intermediate", "Advanced", "Native"}
df_lang["nivel_ok"] = df_lang["level"].isin(NIVELES_VALIDOS)

lang_validos = df_lang[(df_lang["lang_canon"].notna()) & (df_lang["nivel_ok"])]

oferta_idiomas = (lang_validos
                  .drop_duplicates(["user_clean", "lang_canon"])
                  .groupby("lang_canon")["user_clean"].nunique()
                  .to_dict())

# ── Combinar oferta ──
OFERTA = {**oferta_skills, **oferta_idiomas}

def _pesos_por_oferta(reqs):
    """Devuelve {skill_canon: peso} para una oferta. MUST=2, NICE=1."""
    if reqs is None: return {}
    if hasattr(reqs, "tolist"): reqs = reqs.tolist()
    if not isinstance(reqs, (list, tuple)): return {}

    texto_must, texto_nice = "", ""
    for r in reqs:
        if not isinstance(r, dict): continue
        t = str(r.get("text", "")).lower()
        tipo = str(r.get("type", "")).upper()
        if tipo == "MUST_TO_HAVE":   texto_must += " " + t
        elif tipo == "NICE_TO_HAVE": texto_nice += " " + t
        else:                        texto_nice += " " + t

    pesos = {}
    for canon, patron in TODOS_PATRONES.items():
        p = 0
        if re.search(patron, texto_must, re.IGNORECASE): p += 2
        if re.search(patron, texto_nice, re.IGNORECASE): p += 1
        if p > 0: pesos[canon] = p
    return pesos

df_jobs["_pesos"] = df_jobs["requirements"].apply(_pesos_por_oferta)

DEMANDA = defaultdict(int)
for pesos in df_jobs["_pesos"]:
    for canon, peso in pesos.items():
        DEMANDA[canon] += peso

# Cuántas ofertas distintas piden cada skill (sin peso)
oferta_count = defaultdict(int)
for pesos in df_jobs["_pesos"]:
    for canon in pesos:
        oferta_count[canon] += 1

print(f"Skills con oferta: {len(OFERTA)} | con demanda: {len(DEMANDA)}")

# 5. BRECHAS, PRIORIDADES Y ARMAR dashboard_cursos.json
# Universo de skills = unión de las que aparecen en demanda u oferta
universo = sorted(set(DEMANDA) | set(OFERTA))

df_brechas = pd.DataFrame([{
    "skill":     s,
    "tipo":      "hard" if s in HARD_CATALOGO else ("soft" if s in SOFT_CATALOGO else "idioma"),
    "demanda":   DEMANDA.get(s, 0),
    "oferta":    OFERTA.get(s, 0),
    "n_ofertas": oferta_count.get(s, 0),
} for s in universo])

# Normalizar 0-1
df_brechas["demanda_norm"] = df_brechas["demanda"] / df_brechas["demanda"].max()
df_brechas["oferta_norm"]  = df_brechas["oferta"]  / df_brechas["oferta"].max()

# Gap positivo = falta talento. Negativo = sobreoferta.
df_brechas["gap"]     = df_brechas["demanda_norm"] - df_brechas["oferta_norm"]
df_brechas["gap_pos"] = df_brechas["gap"].clip(lower=0)

# ── Cobertura: ¿algún curso activo cubre esta skill? ──
def _es_basura(title, desc):
    t = str(title).lower()
    d = str(desc).lower()
    return (any(p in t for p in ["test","asdasd","ggggg","dasdasd","qweqw","ssdasd","sadddd"])
            or len(set(d.replace(" ",""))) < 8)

df_courses["es_basura"] = df_courses.apply(
    lambda r: _es_basura(r.get("title",""), r.get("description","")), axis=1
)
cursos_activos = df_courses[(df_courses["isActive"] == True) & (~df_courses["es_basura"])].copy()

def _a_texto(v):
    if v is None: return ""
    if hasattr(v, "tolist"): return " ".join(str(x) for x in v.tolist())
    if isinstance(v, (list, tuple)): return " ".join(str(x) for x in v)
    return str(v)

cursos_texto = " ".join(
    (str(r.get("title","")) + " " + str(r.get("description","")) + " " +
     _a_texto(r.get("keywords"))).lower()
    for _, r in cursos_activos.iterrows()
)

def tiene_curso(canon):
    patron = TODOS_PATRONES.get(canon, "")
    return 1 if patron and re.search(patron, cursos_texto, re.IGNORECASE) else 0

df_brechas["cobertura"] = df_brechas["skill"].apply(tiene_curso)

# ── Score ──
df_brechas["score"] = (
    df_brechas["gap_pos"]
    * (1 - df_brechas["cobertura"])
    * np.log1p(df_brechas["demanda"])
)

# ── Table stakes: skills que NO justifican crear curso ──
TABLE_STAKES = {
    # Ofimática universal (miles de cursos gratis, no diferencia)
    "Excel", "Word", "PowerPoint", "Office",
    # Idioma nativo
    "Español",
    # Soft skills transversales (van en taller, no en curso)
    "Trabajo en equipo", "Comunicación efectiva",
    # Rasgos de personalidad (no son enseñables con curso standalone)
    "Compromiso", "Responsabilidad", "Ética",
    "Atención al detalle", "Proactividad", "Adaptabilidad",
    "Calidad del trabajo", "Orientación a resultados",
    "Empatía", "Resiliencia", "Pensamiento crítico",
}
df_brechas["table_stakes"] = df_brechas["skill"].isin(TABLE_STAKES)

# ── Prioridad estratégica ──
def nivel_prioridad(row):
    if row["table_stakes"]:  return "Táctica"
    if row["cobertura"]:     return "Cubierta"
    if row["score"] > 0.15:  return "Alta"
    if row["score"] > 0.05:  return "Media"
    return "Baja"

df_brechas["prioridad"] = df_brechas.apply(nivel_prioridad, axis=1)

# ── Ordenar df_brechas global por score ──
# Desempate por demanda: decenas de skills tienen score 0 y antes salían en orden aleatorio
df_brechas = df_brechas.sort_values(["score", "demanda", "skill"], ascending=[False, False, True]).reset_index(drop=True)

# ── Ranking limpio ──
df_ranking = df_brechas[
    (~df_brechas["table_stakes"]) & (df_brechas["score"] > 0)
].copy().sort_values("score", ascending=False).reset_index(drop=True)

# Precalcular set de skills por oferta (más rápido que buscar en dict cada vez)
df_jobs["_skills_set"] = df_jobs["_pesos"].apply(lambda p: set(p.keys()))

def contexto_skill(skill):
    """Devuelve contexto accionable: áreas, puestos, bundle."""
    mask = df_jobs["_skills_set"].apply(lambda s: skill in s)
    ofertas = df_jobs[mask]
    if len(ofertas) == 0:
        return {"areas": [], "puestos": [], "bundle": [], "n_ofertas": 0}

    # Top 3 áreas donde se pide
    areas = ofertas["area_profesional"].value_counts().head(3)
    areas_out = [{"area": str(k), "ofertas": int(v)} for k, v in areas.items()]

    # 3 puestos de ejemplo (únicos, sin repetir)
    titulos = ofertas["title"].dropna().astype(str)
    titulos = titulos[titulos.str.lower() != "nan"].unique()[:3]
    puestos_out = [str(t) for t in titulos]

    # Bundle: skills que co-ocurren más con esta
    co = defaultdict(int)
    for pesos in ofertas["_pesos"]:
        for otra in pesos:
            if otra != skill:
                co[otra] += 1
    bundle = [k for k, _ in sorted(co.items(), key=lambda x: -x[1])[:5]]

    return {
        "areas":     areas_out,
        "puestos":   puestos_out,
        "bundle":    bundle,
        "n_ofertas": int(len(ofertas)),
    }

# Solo para el top 15 del ranking
contextos = {}
for _, r in df_ranking.head(15).iterrows():
    contextos[r["skill"]] = contexto_skill(r["skill"])

def _a_lista(v):
    """Convierte numpy array / None / str a lista nativa de Python."""
    if v is None: return []
    if hasattr(v, "tolist"): return list(v.tolist())
    if isinstance(v, (list, tuple)): return list(v)
    if isinstance(v, str): return [v] if v.strip() else []
    try:
        import numpy as np
        if isinstance(v, float) and np.isnan(v): return []
    except Exception:
        pass
    return [v]

def top_n_dict(d, n=15, excluir_cero=True):
    items = list(d.items())
    if excluir_cero:
        items = [(k, v) for k, v in items if v > 0]
    items = sorted(items, key=lambda x: -x[1])[:n]
    return [{"valor": k, "count": int(v)} for k, v in items]

# ── KPIs ──
kpi = {
    "total_skills_evaluadas":   int(len(df_brechas)),
    "skills_con_gap":           int((df_brechas["gap"] > 0).sum()),
    "skills_sobreofertadas":    int((df_brechas["gap"] < 0).sum()),
    "skills_sin_curso":         int((df_brechas["cobertura"] == 0).sum()),
    "cursos_activos":           int(len(cursos_activos)),
    "practicantes_con_cv":      int(sk["user_clean"].nunique()) if "user_clean" in sk.columns else 0,
    "practicantes_con_curso":   int(df_enroll["user"].nunique()) if "user" in df_enroll.columns else 0,
    "inscripciones_totales":    int(len(df_enroll)),
}

# ── Brecha por tipo ──
brecha_por_tipo = {}
for tipo in ["hard", "soft", "idioma"]:
    sub = df_brechas[df_brechas["tipo"] == tipo]
    brecha_por_tipo[tipo] = {
        "skills":       int(len(sub)),
        "gap_promedio": round(float(sub["gap"].mean()), 4) if len(sub) else 0,
        "con_gap":      int((sub["gap"] > 0).sum()),
        "con_curso":    int(sub["cobertura"].sum()),
    }

# ── Distribución por área ──
areas_ofertas = top_n_dict(df_jobs["area_profesional"].value_counts().to_dict(), n=15)

# ── Top skills por área ──
def skills_top_por_area(df_j, area, n=8):
    sub = df_j[df_j["area_profesional"] == area]
    d = defaultdict(int)
    for pesos in sub["_pesos"]:
        for k, v in pesos.items():
            d[k] += v
    return top_n_dict(d, n=n)

top_areas     = [a["valor"] for a in areas_ofertas[:8]]
heatmap_areas = {a: skills_top_por_area(df_jobs, a, n=8) for a in top_areas}

# ── Cobertura de cursos activos ──
cursos_cobertura = []
for _, r in cursos_activos.iterrows():
    keywords_lista = _a_lista(r.get("keywords"))
    texto = (
        str(r.get("title","")) + " " +
        str(r.get("description","")) + " " +
        " ".join(str(k) for k in keywords_lista)
    ).lower()

    cubre = [canon for canon, patron in TODOS_PATRONES.items()
             if re.search(patron, texto, re.IGNORECASE)]

    cursos_cobertura.append({
        "titulo":           str(r.get("title","")),
        "tipo":             str(r.get("type","")),
        "nivel":            str(r.get("level","")),
        "keywords":         [str(k) for k in keywords_lista],
        "skills_cubiertas": cubre,
    })

# ── Scatter ──
scatter = df_brechas.head(40)[["skill","tipo","demanda","oferta","gap","score","cobertura"]].to_dict(orient="records")

# ── Ranking limpio para el dashboard (con contexto accionable) ──
cols_ranking = ["skill","tipo","demanda","oferta","gap","score","cobertura","prioridad"]
cols_ranking = [c for c in cols_ranking if c in df_ranking.columns]

top_cursos_a_crear = []
for r in df_ranking.head(15).to_dict(orient="records"):
    item = {c: r[c] for c in cols_ranking}
    item["contexto"] = contextos.get(r["skill"], {"areas": [], "puestos": [], "bundle": [], "n_ofertas": 0})
    top_cursos_a_crear.append(item)

agregados = {
    "kpis":               kpi,
    "brecha_por_tipo":    brecha_por_tipo,
    "areas_ofertas":      areas_ofertas,
    "heatmap_areas":      heatmap_areas,
    "cursos_cobertura":   cursos_cobertura,
    "top_cursos_a_crear": top_cursos_a_crear,
    "top_brechas":        df_brechas.sort_values(["score", "gap"], ascending=False, kind="stable").head(30).to_dict(orient="records"),
    "top_sobreoferta":    df_brechas[df_brechas["gap"] < 0].nsmallest(15, "gap").to_dict(orient="records"),
    "scatter":            scatter,
    "por_prioridad":      df_brechas["prioridad"].value_counts().to_dict(),
}

payload_cursos = {
    "meta": {
        "fecha_generacion": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "total_skills":     len(df_brechas),
        "total_cursos":     len(cursos_activos),
        "nota": "Score = gap_pos × (1 − cobertura) × log(1 + demanda). "
                "Excluye 'table stakes' (ofimática universal, soft skills transversales, rasgos de personalidad). "
                "Mide urgencia de crear curso: alta demanda, baja oferta de talento, sin curso existente.",
    },
    "agregados":         sanitizar(agregados),
    "brechas_completas": sanitizar(df_brechas.to_dict(orient="records")),
}

print(f"dashboard_cursos armado: {len(df_brechas)} skills, {len(cursos_activos)} cursos activos")

# 6. OCULTAR DATOS PERSONALES, VALIDAR Y GUARDAR
if not INCLUIR_DATOS_PERSONALES:
    for i, fila in enumerate(payload_data["detalle"]["postulaciones"], 1):
        fila["nombre"], fila["email"] = f"Candidato {i:04d}", "Oculto"
print(f"Nombres y correos: {'incluidos' if INCLUIR_DATOS_PERSONALES else 'ocultos'}")

def validar(nuevo, ruta, n_nuevo, contar):
    """Detiene el guardado si faltan secciones o el volumen cae más de 50% frente al archivo anterior."""
    if not os.path.exists(ruta):
        return
    with open(ruta, encoding="utf-8") as f:
        viejo = json.load(f)
    faltan = set(viejo) - set(nuevo)
    if faltan:
        raise SystemExit(f"ERROR: faltan secciones: {faltan}")
    n_viejo = contar(viejo)
    if n_nuevo < n_viejo * 0.5:
        raise SystemExit(f"ERROR: {ruta} cayó de {n_viejo:,} a {n_nuevo:,} registros. No se actualiza.")
    print(f"  {os.path.basename(ruta)}: {n_viejo:,} -> {n_nuevo:,}")

def guardar(payload, ruta):
    texto = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    with open(ruta + ".tmp", "w", encoding="utf-8") as f:
        f.write(texto)
    os.replace(ruta + ".tmp", ruta)
    print(f"  Guardado {ruta} ({os.path.getsize(ruta)/1024:.1f} KB)")

if len(payload_data["detalle"]["postulaciones"]) != n_apps:
    raise SystemExit("ERROR: hay postulaciones duplicadas por un cruce.")

validar(payload_data, OUTPUT_JSON, payload_data["meta"]["total_ofertas"], lambda d: d["meta"]["total_ofertas"])
validar(payload_cursos, OUTPUT_JSON_CURSOS, payload_cursos["meta"]["total_skills"], lambda d: d["meta"]["total_skills"])
guardar(payload_data, OUTPUT_JSON)
guardar(payload_cursos, OUTPUT_JSON_CURSOS)

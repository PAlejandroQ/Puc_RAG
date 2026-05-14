from datetime import datetime

def safe_creation_date(pdf_meta):
    try:
        # algunos PDFs tienen /CreationDate como 'D:20260310123456Z'
        date_str = pdf_meta.get("CreationDate", "")
        if date_str.startswith("D:"):
            date_str = date_str[2:]
        # parsear manualmente
        dt = datetime.strptime(date_str[:14], "%Y%m%d%H%M%S")
        return dt.isoformat()
    except Exception:
        # fallback seguro
        return datetime.utcnow().isoformat()
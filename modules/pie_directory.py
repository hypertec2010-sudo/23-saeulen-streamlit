"""User-scoped Pie names and read-back verification. No market data calls."""
from copy import deepcopy
from modules import pie_planner as engine

NAMESPACE='pie_directory_v1'
SCHEMA=1


def supported(storage):
    return callable(getattr(storage,'load_result',None)) and callable(getattr(storage,'save_result',None))


def read(storage):
    owner=str(getattr(storage,'user_id','') or '')
    empty=dict(owner=owner,schema=SCHEMA,names=[],last_name='')
    if not owner:raise ValueError('Nutzerzuordnung fehlt.')
    if not supported(storage):return empty
    result=storage.load_result(NAMESPACE,force_refresh=True)
    if not result.ok:raise RuntimeError('Pie-Verzeichnis konnte nicht gelesen werden; vorhandene Daten bleiben erhalten.')
    if not result.found:return empty
    data=result.data
    if (not isinstance(data,dict) or data.get('owner')!=owner or data.get('schema')!=SCHEMA
            or not isinstance(data.get('names'),list) or any(not isinstance(n,str) or not n.strip() for n in data['names'])):
        raise ValueError('Pie-Verzeichnis nicht eindeutig diesem Nutzer zuordenbar.')
    return deepcopy(data)


def remember(storage,name):
    directory=read(storage)
    if not supported(storage):return directory
    name=str(name).strip()
    if not name:raise ValueError('Pie-Name fehlt.')
    directory['names']=sorted(set(directory['names'])|{name})
    directory['last_name']=name
    result=storage.save_result(NAMESPACE,directory)
    if not result.ok:raise RuntimeError('Pie ist gespeichert, aber die Namensliste konnte nicht aktualisiert werden. Laden über den genauen Namen bleibt möglich.')
    return directory


def load_book(storage,name):
    book=engine.load(storage,name)
    if not book.get('config'):
        raise ValueError('Unter „'+str(name)+'“ wurde für diesen Nutzer kein gespeicherter Pie gefunden. Den ursprünglichen Pie-Namen verwenden.')
    return book


def save_book(storage,name,payload):
    saved=engine.save(storage,name,payload)
    backend=str(getattr(storage,'last_backend','') or '')
    remote=bool(getattr(storage,'remote_enabled',False))
    if (remote and getattr(storage,'degraded',False)) or (getattr(storage,'requested_backend','local')=='supabase' and not remote):
        raise RuntimeError('Pie nur lokal gespeichert: Cloud-Speichern ist fehlgeschlagen. Kein bestätigter Cloud-Speicherstand. Lokalen Bestand erhalten und Speicherstatus prüfen; nicht erneut importieren.')
    saved['_book_backend']=backend
    # Success must mean the book can actually be read again, not just that a
    # local fallback accepted a write while a stale remote value shadows it.
    checked=engine.load(storage,name)
    if checked.get('config')!=saved.get('config'):
        raise RuntimeError('Speicherprüfung fehlgeschlagen: Zurückgelesener Pie entspricht nicht dem gespeicherten Bestand. Speicherstatus prüfen; nicht erneut importieren oder überschreiben.')
    try:
        directory=remember(storage,name)
        saved['_directory']=directory
    except (ValueError,RuntimeError) as exc:
        saved['_directory_warning']=str(exc)
    return saved

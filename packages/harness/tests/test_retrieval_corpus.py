"""Retrieval sobre el corpus real (BGE-M3 + BM25): preguntas típicas → sección esperada en el top 3.

Lento (baja y corre BGE-M3): `pytest -m slow packages/harness/tests/test_retrieval_corpus.py`.
"""

from pathlib import Path

import pytest

from paceron_harness.rag.corpus import load_corpus
from paceron_harness.rag.index import Index

CORPUS = Path(__file__).resolve().parents[3] / "corpus" / "rag"
R, T = ["runner"], ["runner", "trainer"]
CASES = [
    ("cómo me uno a un equipo", R, "equipos-buscar-unirse"),
    ("quiero ser entrenador", R, "roles-activar-entrenador"),
    ("cómo creo un equipo", R, "equipos-lista|roles-que-hace-cada-uno|roles-activar-entrenador"),
    ("cómo creo un equipo", T, "equipos-crear"),
    ("me olvidé la contraseña", R, "cuenta-contrasena"),
    ("cómo pago la cuota", R, "pagos-cuota-corredor"),
    ("dónde descargo el comprobante de pago", R, "pagos-finanzas"),
    ("cómo cobro a mis corredores", T, "pagos-cobros-entrenador"),
    ("qué incluye el tier premium", T, "pagos-tiers"),
    ("cómo registro asistencia con el qr", R, "asistencia-qr-corredor"),
    ("cómo tomo asistencia", T, "asistencia-gestion"),
    ("cómo empiezo un entrenamiento", R, "entrenar-iniciar"),
    ("puedo saltear una serie", R, "entrenar-en-curso"),
    ("cargar a mano una sesión que hice sin la app", R, "entrenar-registro"),
    ("comparar lo que hice con lo planificado", R, "entrenar-comparacion"),
    ("cómo armo un plan de entrenamiento", T, "catalogo-planes"),
    ("crear un ejercicio de elongación", T, "catalogo-ejercicios"),
    ("asignar una sesión a un día del calendario", T, "calendario-asignar-dia"),
    ("estampar un plan en el calendario del grupo", T, "calendario-estampar-lote"),
    ("dónde veo mis entrenamientos de la semana", R, "calendario-corredor"),
    ("cómo funciona la racha", R, "gamificacion-rachas"),
    ("qué logros hay", R, "gamificacion-logros"),
    ("cómo corro una competencia por trayectoria", R, "gamificacion-competencias-corredor"),
    ("crear una competencia", T, "gamificacion-competencias-entrenador"),
    ("cómo invito a un corredor", T, "equipos-invitar"),
    ("aceptar solicitudes de ingreso", T, "equipos-solicitudes"),
    ("cambiar de perfil corredor a entrenador", T, "roles-cambiar"),
    ("cambiar el tema oscuro", R, "cuenta-ajustes"),
    ("no quiero que me inviten a equipos", R, "cuenta-ajustes|equipos-invitaciones-recibidas"),
    ("borrar mi cuenta", R, "cuenta-baja"),
    ("mover un corredor a otro grupo", T, "equipos-gestion-corredores|grupos-gestionar"),
    ("crear un grupo", T, "grupos-gestionar"),
    ("ver el ranking del equipo", R, "gamificacion-leaderboard"),
    ("ver mis métricas de rendimiento", R, "rendimiento-equipo|rendimiento-inicio-corredor"),
    ("dirigir una sesión presencial en vivo", T, "entrenar-sesion-presencial-entrenador"),
    ("paceron es responsable si mi entrenador no me da el servicio", R, "legal-terminos"),
    ("funciona en la web", R, "cuenta-app-web"),
    ("cambiar mi foto de perfil", R, "cuenta-perfil"),
    ("aceptar una invitación", R, "equipos-invitaciones-recibidas"),
    ("salir de mi grupo", R, "grupos-corredor|equipos-detalle-corredor"),
    # Negativos: lo que el corredor no puede hacer tiene que encontrarse igual.
    ("hola como borro un equipo", R, "equipos-permisos-corredor"),
    ("puedo expulsar a un compañero de equipo?", R, "equipos-permisos-corredor"),
    ("cómo me salgo de un equipo", R, "equipos-permisos-corredor"),
    ("cómo elimino mi equipo", T, "equipos-eliminar"),
    ("no puedo eliminar el equipo, dice miembros activos", T, "equipos-eliminar"),
    ("cómo saco a un corredor del equipo", T, "equipos-gestion-corredores"),
    ("cuánto dura el código para recuperar la contraseña", R, "cuenta-contrasena"),
    ("no me deja dar de baja el perfil de entrenador", T, "roles-baja-entrenador"),
    ("cuántos días puede tener un plan", T, "catalogo-planes"),
    ("cómo borro mi cuenta", R, "cuenta-baja"),
    ("cómo exporto mis datos a Strava", R, "entrenar-otras-apps"),
    ("se puede conectar con mi reloj garmin", R, "entrenar-otras-apps"),
    ("y la vitrina con estampas?", R, "gamificacion-vitrina"),
    ("cómo gano un trofeo", R, "gamificacion-vitrina"),
    ("como veo los logros", R, "gamificacion-logros"),
    ("puedo mandarle un mensaje a un compañero durante la sesión presencial", R, "entrenar-mensajes-en-vivo"),
    ("hay chat en la app?", R, "entrenar-mensajes-en-vivo"),
    ("veo en el mapa dónde están mis corredores?", T, "entrenar-sesion-presencial-entrenador"),
    ("puedo ver en el mapa dónde está mi entrenador", R, "entrenar-en-curso|entrenar-mensajes-en-vivo"),
    ("cuántos integrantes puede tener mi equipo", T, "equipos-crear|pagos-tiers"),
    ("cuál es la cuota mínima que puedo cobrar", T, "pagos-cobros-entrenador|equipos-crear"),
    ("no me deja cerrar la competencia", T, "gamificacion-competencias-entrenador"),
    ("se puede editar el entrenamiento de hoy si ya empezó la presencial", T, "calendario-asignar-dia"),
    ("puedo marcar asistencia si entreno en mi casa", R, "asistencia-qr-corredor"),
    ("si quiero reportar bugs a quien le aviso?", T, "cuenta-acerca-de-paceron"),
    ("de donde pueden mis amigos descargar la app?", R, "cuenta-acerca-de-paceron"),
    ("quienes son los dueños de la app?", R, "cuenta-acerca-de-paceron"),
    ("que pasa si me pierdo mientras hago un entrenamiento", R, "entrenar-seguridad"),
    ("cuanto cuesta ser entrenador?", R, "roles-activar-entrenador"),
    ("cuanto dinero puedo ganar al mes como entrenador?", T, "pagos-cobros-entrenador"),
    ("qué significa cada indicador en la pantalla de finanzas", T, "pagos-cobros-entrenador|pagos-finanzas"),
    ("como entrenador, puedo formar parte de mi propio grupo?", T, "grupos-gestionar"),
    ("esta app hace facturación para el entrenador?", T, "pagos-cobros-entrenador"),
]


@pytest.mark.slow
def test_hit_at_3_real_corpus():
    from paceron_harness.rag.embedder import BGEM3Embedder

    idx = Index.build(load_corpus(CORPUS), BGEM3Embedder(), cache_dir=Path.home() / ".cache" / "paceron-ai")
    misses = []
    for query, roles, expected in CASES:
        got = [s.id for s in idx.search(query, roles)]
        if not any(e in got for e in expected.split("|")):
            misses.append((query, got, expected))
    # Tolerancia de 1 fallo: el corpus lo revisa Juan y puede cambiar redacciones.
    assert len(misses) <= 1, misses

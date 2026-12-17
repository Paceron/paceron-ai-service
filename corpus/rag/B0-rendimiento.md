<area id="rendimiento" title="Inicio, métricas y rendimiento">
Dónde ver tus números en Paceron. El Inicio es la primera pantalla después de entrar y cambia según el perfil: al corredor le muestra su próximo entrenamiento, su racha, el logro más cercano, sus números del período, sus competencias y sus entrenamientos recientes; al entrenador, un resumen de sus equipos con sesiones realizadas, cobros y corredores activos. Además, cada equipo tiene la pestaña Rendimiento, un tablero de métricas deportivas calculadas a partir de las series registradas: ritmo, volumen, consistencia, cumplimiento y progresión, con filtros, comparaciones entre períodos o sesiones, ranking y exportación. El corredor ve ahí solo sus propias series; el entrenador ve las de todo el equipo, por grupo o por corredor.
</area>

<section id="rendimiento-inicio-corredor" area="rendimiento" title="El Inicio del corredor" role="runner" source="app/(tabs)/index.jsx, app/(tabs)/index.web.jsx">
Con el perfil de corredor, el Inicio te muestra:
- Siguiente entrenamiento: el próximo que tenés asignado (o el anterior), para ir directo.
- Tenés cuotas vencidas o Cuotas por vencer, si debés alguna cuota, con el botón para pagar.
- Estado de racha de los últimos 7 días y el Logro más cercano.
- Tus números: Números generales o por tipo de ejercicio (Ritmo continuo, Velocidad en tiempo, Velocidad en distancia), por Mes, Semana o Día. Muestra distancia recorrida, mayor distancia en un día, mejor velocidad, velocidad promedio y mejor tiempo, según el tipo.
- Tus competencias activas, con Ver todas las competencias.
- Tus entrenamientos recientes de los últimos 90 días, con Ver historial de entrenamientos.

En el celular deslizá hacia abajo para actualizar.
</section>

<section id="rendimiento-inicio-entrenador" area="rendimiento" title="El Inicio del entrenador" role="trainer" source="app/(tabs)/index.jsx">
Con el perfil de entrenador, el Inicio muestra tu próximo entrenamiento y un Resumen del período de tus equipos:
- Sesiones programadas / realizadas: una sesión cuenta como realizada si tiene al menos una asistencia registrada.
- Presenciales programadas / realizadas.
- Cobrado: los cobros de cuotas aprobados en el período, ya descontada la comisión de Paceron.
- Adeudado: las cuotas sin pagar que vencen en el período.
- Tu estructura actual: equipos activos y corredores activos (cada corredor cuenta una sola vez aunque esté en varios equipos).

Tocá el ícono de información de cada número para ver cómo se calcula.
</section>

<section id="rendimiento-equipo" area="rendimiento" title="Pestaña Rendimiento del equipo" role="both" source="app/(tabs)/teams/[teamId]/dashboard.jsx">
Entrá al equipo y abrí la pestaña Rendimiento. Ves las Métricas deportivas del período a partir de las series registradas:
- Rendimiento del período y Series válidas, comparado con el período anterior.
- El perfil en cinco ejes: Ritmo, Volumen, Variación de Velocidad (Consistencia), Cumplimiento y Progresión.
- Comparación de rendimiento entre sesiones o períodos: elegí A y B y tocá Comparar sesiones.

Con Filtros de rendimiento elegís período, grupo, corredor y ejercicio, y tocás Aplicar los filtros. Como corredor ves solo Tus series y Tu perfil en cinco ejes; como entrenador, Todo el equipo, el perfil del equipo y el Ranking del equipo.

En Calidad de datos ves avisos: series no calculables por falta de un dato, series evaluadas con el tiempo total en vez del activo, o sesiones sin cerrar que todavía no entran en los números.

Para exportar: el CSV descarga una fila por serie del ejercicio elegido y el PDF genera el resumen del período. Si no hay datos, registrá entrenamientos o ampliá el rango de fechas.
</section>

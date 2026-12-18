<area id="calendario" title="Calendario de entrenamientos">
El calendario muestra qué toca entrenar cada día. Cada grupo de un equipo tiene su propio calendario, que arma el entrenador: en cada día asigna un entrenamiento (una sesión del catálogo), otra actividad (por ejemplo elongación o un encuentro) o lo deja libre, con horario y, si es presencial, con lugar. También puede estampar un plan completo a partir de una fecha, editar varios días en lote, desplazar días o cancelar una sesión. El corredor ve en Entrenamientos lo que le asignaron a sus grupos, de todos sus equipos juntos o filtrando por equipo, y desde cada día arranca el entrenamiento. Además hay una pestaña Historial con lo ya registrado. Los días que ya pasaron no se pueden modificar; el día de hoy se puede editar hasta la medianoche (hora de Argentina), aunque la presencial ya haya empezado.
</area>

<section id="calendario-corredor" area="calendario" title="Ver tus entrenamientos" role="runner" source="app/(tabs)/calendar.jsx">
Con el perfil de corredor entrá a Entrenamientos. Tiene dos pestañas:
- Calendario: tus entrenamientos asignados. Podés ver todos tus equipos juntos o elegir uno en Equipo, y moverte con Período anterior y Período siguiente. Abajo ves Próximos entrenamientos. Tocá un día para ver el detalle: la sesión, sus ejercicios, el horario y si es presencial. Desde ahí tocás Ir a entrenamiento para empezarlo o Registro de Sesión para ver o cargar lo que hiciste. Una sesión cancelada por el entrenador aparece como "Sesión cancelada".
- Historial: lo que ya registraste. Filtrá por equipo y grupo, ordená por más recientes o más antiguas y usá Cargar más para ver más. Desde Historial también tenés Comparar entrenamientos. Si querés borrar registros, entrá en modo selección, marcá los que quieras y tocá Eliminar seleccionados.

Si no ves nada, puede que tu entrenador todavía no haya asignado entrenamientos a tu grupo.
</section>

<section id="calendario-entrenador" area="calendario" title="Calendario del entrenador" role="trainer" source="app/(tabs)/administered-calendar.jsx">
Con el perfil de entrenador, Entrenamientos te muestra la agenda de todos tus equipos y grupos juntos, con un resumen de los próximos 7 días y los equipos con agenda. Podés filtrar por equipo y por grupo. En la pestaña Historial elegís un equipo para ver lo que registraron sus corredores.

Para editar el calendario de un grupo tocá Abrir calendario de un grupo, elegí el equipo y el grupo y tocá Ir al calendario del grupo. También llegás desde el equipo: pestaña Grupos, Ver calendario del grupo.

Desde el detalle de un día en esta vista podés editar, vaciar el día o cancelar la sesión.
</section>

<section id="calendario-asignar-dia" area="calendario" title="Asignar un entrenamiento a un día" role="trainer" source="app/(tabs)/teams/[teamId]/groups/[groupId]/calendar/[date].jsx">
En el calendario del grupo tocá el día y elegí Asignar (o Editar si ya tiene algo). En Nueva asignación elegí el tipo:
- Entrenamiento: elegí una Sesión del catálogo.
- Otra actividad: escribí el Nombre de la actividad (por ejemplo "Elongación").

Después indicá ¿Es presencial?. Si es presencial, cargá el horario de inicio y fin y elegí la ubicación del encuentro. Si no, el horario es opcional: cargá los dos o ninguno. Guardá y vas a ver "Asignación guardada".

Al asignar una sesión se guarda una copia congelada: si después la editás en el catálogo, el día asignado no cambia. Si una presencial se superpone en horario con otra presencial del mismo grupo o de otro de tus equipos, no se guarda ("colisión presencial con otro equipo"); si choca con otro grupo del mismo equipo, solo te avisa. En una presencial el horario de fin tiene que ser posterior al de inicio.

En el mismo día podés Borrar esta asignación, Vaciar día o Cancelar esta sesión. Cancelar solo se puede en un día con un entrenamiento asignado, no en otra actividad. Los días que ya pasaron quedan como historial ("Este día ya pasó") y no se pueden editar ni vaciar, pero si tenían un entrenamiento todavía podés cancelarlo. El día de hoy se puede editar hasta la medianoche, aunque la presencial ya haya empezado.
</section>

<section id="calendario-estampar-lote" area="calendario" title="Estampar un plan y editar varios días" role="trainer" source="app/(tabs)/teams/[teamId]/groups/[groupId]/calendar/index.jsx">
En el calendario de un grupo tenés herramientas para trabajar con muchos días:
- Estampar plan: tocá un día, Estampar plan, y elegí un plan de tu catálogo (tiene que ser tuyo). El día 1 del plan cae en ese día y los siguientes, uno por día. Antes de guardar ves una vista previa: los días que ya tenían algo se marcan "Se pisa" o "Se conserva"; tocá para elegir. Si aparece "El calendario cambió", revisá la vista previa de nuevo.
- Editar en lote: seleccioná varias fechas y agregá la misma asignación a todas; lo que ya tenían no se toca. Con Vaciar en lote borrás lo asignado en los días elegidos.
- Desplazar desde acá: corre ese día y todos los siguientes la cantidad de días que elijas, con Más días o Menos días. No se puede si el corrimiento hace chocar dos fechas que ya tienen algo asignado ni si toca días que ya pasaron.
- Cancelar sesión: deja el día marcado como cancelado para tus corredores.

Desde el calendario del grupo también tenés accesos directos a las pestañas Planes, Sesiones y Ejercicios del Catálogo. Ninguna de estas acciones puede tocar días que ya pasaron.
</section>

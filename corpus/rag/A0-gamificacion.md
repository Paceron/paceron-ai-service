<area id="gamificacion" title="Rachas, logros, competencias y leaderboard">
La parte de juego de Paceron, pensada para motivar al corredor. Las rachas cuentan días seguidos cumpliendo los entrenamientos asignados. Los logros se desbloquean solos al llegar a ciertas metas: sesiones terminadas, kilómetros acumulados, rachas, sesiones con GPS o asistencias. Las competencias son desafíos dentro de un equipo entre varios corredores, por métrica (por ejemplo, quién suma más distancia en un período) o por trayectoria (correr una ruta marcada en el mapa). El leaderboard de cada equipo ordena a los corredores según una métrica y un período. Rachas, logros, tus competencias y la vitrina de trofeos están en la pantalla Logros, que abrís desde el menú; las competencias y el leaderboard de cada equipo están en las pestañas del equipo. Un punto rojo avisa cuando hay novedades.
</area>

<section id="gamificacion-rachas" area="gamificacion" title="Rachas" role="runner" source="app/(tabs)/achievements.jsx">
Abrí Logros desde el menú, pestaña Rachas. Hay dos rachas, cada una con los días actuales y tu Mejor racha:
- Entrenamientos consecutivos: suma un día cuando terminaste todas las sesiones de entrenamiento asignadas ese día.
- Días entrenando: suma un día cuando terminaste al menos una de las sesiones asignadas ese día.

Entrenamientos consecutivos se corta si un día quedó sin terminar alguno de los entrenamientos asignados; Días entrenando, solo si ese día no terminaste ninguno. Los días de descanso, las otras actividades, las sesiones canceladas y los días sin nada asignado no cortan la racha, pero tampoco suman. El día de hoy nunca te corta la racha: suma recién cuando lo completás.

Abajo ves los días de la semana con su estado; tocá una de las dos rachas para verla, y moverte con Semana anterior, Semana siguiente o Volver a la semana actual. En el Inicio también aparece el estado de tu racha.
</section>

<section id="gamificacion-logros" area="gamificacion" title="Logros y vitrina" role="runner" source="app/(tabs)/achievements.jsx">
En Logros, pestaña Logros, ves todos los logros con tu progreso. Se desbloquean solos cuando cumplís la meta:
- Primer paso: terminaste tu primera sesión.
- Racha de 3, 7, 14, 30 y 60: días seguidos con entrenamiento completo.
- Primeros 10K, 50K acumulados y 100K acumulados: distancia sumada en tu historial.
- 42K en una sesión: una sola sesión de al menos 42,2 km.
- 5, 25, 50, 100 y 200 sesiones terminadas.
- Primer GPS, 10 GPS y 50 GPS: sesiones terminadas con recorrido GPS.
- Madrugador: 5 sesiones empezadas antes de las 8:00.
- Primer día en equipo y 10 días en equipo: días distintos con asistencia confirmada.

La pestaña Vitrina muestra los trofeos que ganaste en competencias. En el Inicio, la tarjeta Logro más cercano te muestra el que tenés más cerca de desbloquear.
</section>

<section id="gamificacion-competencias-corredor" area="gamificacion" title="Participar en competencias" role="runner" source="app/route-attempt-pre-start.jsx, app/route-attempt-live.jsx, app/(tabs)/route-attempt-detail.jsx">
Las competencias de un equipo están en su pestaña Competencias, dividida en Activas, Pendientes y Finalizadas. Las tuyas, de todos tus equipos, también están en Logros, pestaña Competencias (Activas e Historial).

En cada competencia podés tocar Ver ranking y Participantes. Hay dos tipos:
- Por métrica: no tenés que hacer nada especial; cuentan tus entrenamientos registrados entre las fechas de la competencia.
- Por trayectoria: si participás, tocá Correr esta trayectoria. La app te lleva al punto de inicio y te avisa "Estás en el punto de inicio" cuando llegás; necesitás la ubicación activada. Después corrés el recorrido; para cancelar, mantené presionado. Lo recorrido queda guardado, pero un intento cancelado no se puede reanudar. Puede haber un máximo de intentos por corredor. Al terminar ves el detalle de tu intento. Esto solo funciona en la app del celular.

También podés proponer una competencia con Nueva competencia: queda Pendiente de aprobación hasta que el entrenador la apruebe o la rechace, y mientras tanto podés cancelar tu propuesta.
</section>

<section id="gamificacion-competencias-entrenador" area="gamificacion" title="Crear y administrar competencias" role="trainer" source="app/(tabs)/teams/[teamId]/index.jsx">
En el equipo abrí la pestaña Competencias y tocá Nueva competencia. Completá:
- Tipo de competencia: Por métrica (Distancia, Tiempo de entrenamiento, Mejor ritmo o Velocidad pico) o Por trayectoria (dibujá en el mapa una ruta de al menos 2 puntos y elegí el radio de aceptación, entre 5 y 500 metros).
- Desde y Hasta.
- Participantes: al menos 2. Podés acotarla a un grupo.
- Máximo de intentos por corredor, opcional, para las de trayectoria.

Las propuestas de tus corredores aparecen en Pendientes: tocá Aprobar o Rechazar. Para terminar una competencia activa tocá Cerrar competencia: se calculan los resultados y pasa al historial. Esta acción no se puede deshacer.
</section>

<section id="gamificacion-leaderboard" area="gamificacion" title="Leaderboard del equipo" role="both" source="app/(tabs)/teams/[teamId]/index.jsx">
Cada equipo tiene la pestaña Leaderboard, con el ranking de sus corredores. Elegí la métrica: Distancia, Tiempo de entrenamiento, Mejor ritmo, Velocidad pico, Entrenamientos realizados o Asistencias. Elegí el período: Última semana, Último mes, Último año, o tocá Editar rango para elegir fechas. También ves el Récord del equipo en esa métrica. Si no aparece nada, todavía no hay datos para esa métrica en ese período.
</section>

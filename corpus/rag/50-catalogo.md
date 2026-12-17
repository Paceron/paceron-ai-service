<area id="catalogo" title="Catálogo: ejercicios, sesiones y planes">
El Catálogo es la biblioteca de entrenamientos del entrenador. Tiene tres pestañas: Planes, Sesiones y Ejercicios. Un ejercicio es la unidad básica (por ejemplo un ritmo continuo o una elongación), con su tipo y sus objetivos de distancia, tiempo o velocidad. Una sesión es un entrenamiento de un día: una lista ordenada de ejercicios, cada uno con su rol (entrada en calor, principal o vuelta a la calma) y opcionalmente repetido en series. Un plan es una secuencia de días, cada uno con sesiones, una actividad o descanso. Lo que armás en el Catálogo no le llega a nadie hasta que lo asignás en el calendario de un grupo, ya sea día por día o estampando un plan completo. Al asignar se guarda una copia, así que editar el catálogo después no cambia lo ya asignado. El Catálogo solo lo ve el perfil de entrenador.
</area>

<section id="catalogo-ejercicios" area="catalogo" title="Crear y administrar ejercicios" role="trainer" source="app/(tabs)/training-plans/index.jsx">
Entrá a Catálogo, pestaña Ejercicios, y tocá Crear ejercicio. Completá:
- Tipo: Liviano (calentamiento o recuperación), Elongación, Ritmo continuo, Velocidad en tiempo o Velocidad en distancia.
- Nombre y Descripción (opcional).
- Los objetivos que pide cada tipo: Distancia Objetivo, Tiempo Objetivo y Velocidad Promedio. La velocidad se recalcula sola cuando cambiás distancia o tiempo. Liviano pide distancia o tiempo; Ritmo continuo pide distancia y tiempo; Velocidad en tiempo pide tiempo; Velocidad en distancia pide distancia.
- Grupo muscular, solo para Elongación (cuádriceps, isquiotibiales, gemelos, glúteos, aductores, psoas, zona lumbar o core).

En la lista podés usar Buscar ejercicio. Desde Más opciones de cada ejercicio podés editarlo, clonarlo o eliminarlo, y ver en qué sesiones se usa. También podés seleccionar varios con Agregar a la selección y después usar Adjuntar a sesión existente o eliminarlos juntos.
</section>

<section id="catalogo-sesiones" area="catalogo" title="Crear y editar sesiones de entrenamiento" role="trainer" source="app/(tabs)/training-plans/sessions/create.jsx, app/(tabs)/training-plans/sessions/[sessionId]/edit.jsx">
Entrá a Catálogo, pestaña Sesiones, y tocá Crear sesión. Poné un Nombre (por ejemplo "Series de velocidad") y una descripción opcional.

Para sumar ejercicios usá el Catálogo de ejercicios que aparece al costado: en la web arrastrá un ejercicio a la lista; en el celular mantenelo presionado. Si te falta uno, tocá Crear ejercicio desde ahí mismo. En cada fila elegí el Rol: Entrada en calor, Ejercicio Principal o Vuelta a la calma. Si el ejercicio se repite, marcá Serie repetida y cargá las repeticiones y el descanso en minutos entre series. Para cambiar el orden, mantené presionada una fila y arrastrala. Con Quitar ejercicio la sacás.

Una sesión tiene que tener al menos un ejercicio de cada rol (entrada en calor, principal y vuelta a la calma); si falta alguno, la app te avisa cuál y no te deja guardarla.

Tocá Crear sesión para guardarla. Desde Más opciones de cada sesión podés Editar, Clonar o Eliminar. Si editás una sesión que ya asignaste en un calendario, los días ya asignados no cambian.
</section>

<section id="catalogo-planes" area="catalogo" title="Crear y editar planes de entrenamiento" role="trainer" source="app/(tabs)/training-plans/create.jsx, app/(tabs)/training-plans/[planId]/index.jsx, app/(tabs)/training-plans/[planId]/edit.jsx">
Entrá a Catálogo, pestaña Planes, y tocá Crear plan. Completá Nombre del plan (por ejemplo "Base 5K — nivel inicial") y una descripción opcional sobre para quién es y qué objetivo tiene.

En Días del plan elegí la Cantidad de días o usá Agregar día y Quitar último día. Un plan tiene entre 2 y 31 días. En cada día cargá sesiones del catálogo o una actividad; un día sin nada queda como día de descanso. Tocá Crear plan para guardarlo.

Al abrir un plan ves Sobre el plan y sus días, en vista Calendario o Lista, y podés filtrar por actividades, descansos u otras. Ahí tenés:
- Editar: cambiar datos y días, y Guardar cambios.
- Clonar: crea una copia en tu catálogo personal.
- Borrar: elimina el plan.
- Exportar el plan en PDF: genera un PDF con el resumen y el detalle día por día, para imprimir o compartir.

Para que tus corredores lo vean, estampá el plan en el calendario de un grupo.
</section>

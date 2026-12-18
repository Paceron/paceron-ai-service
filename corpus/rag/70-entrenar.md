<area id="entrenar" title="Registrar y revisar entrenamientos">
Cómo se registra un entrenamiento en Paceron. El corredor abre el día en Entrenamientos y arranca la sesión desde la app del celular: la app lo guía ejercicio por ejercicio y serie por serie, mide tiempo y distancia con GPS y guarda todo, incluso sin conexión. Si la sesión es presencial, el corredor espera en una sala de espera hasta que el entrenador la abre, y durante la sesión pueden mandarse mensajes. Al terminar, el corredor puede revisar y corregir lo registrado en Registro de Sesión, cargar a mano lo que faltó, agregar anotaciones y comparar lo que hizo con lo planificado. El entrenador, en las sesiones presenciales, abre la sesión, sigue en vivo a los participantes y la finaliza para todos. Iniciar y registrar en vivo solo funciona en la app nativa del celular, no en la web.
</area>

<section id="entrenar-iniciar" area="entrenar" title="Empezar un entrenamiento" role="runner" source="app/(tabs)/training-session/index.jsx">
1. Entrá a Entrenamientos, tocá el día y después Ir a entrenamiento.
2. En la pantalla previa ves la sesión. Tocá Iniciar entrenamiento. La primera vez la app te pide permiso de ubicación para medir distancia con GPS.

Si la sesión es presencial, primero entrás a la sala de espera: "esperando que el entrenador inicie la sesión". Cuando el entrenador la abre, ves "El entrenador abrió la sesión. Ya podés iniciar." Si el entrenador ya la cerró, te lo avisa y no la podés empezar. Desde esa misma pantalla también podés Registrar asistencia.

Esto solo funciona en la app del celular; en la web vas a ver que el inicio y registro del entrenamiento solo está disponible en la app nativa. Si ya pasó la sesión o no la hiciste con la app, podés cargarla a mano desde Registro de Sesión.
</section>

<section id="entrenar-en-curso" area="entrenar" title="Durante el entrenamiento" role="runner" source="app/training-session-active.jsx, app/training-session-live.jsx">
La sesión se recorre ejercicio por ejercicio. Cada serie se habilita cuando completás las anteriores.
- Para arrancar una serie tocá Play: arranca después de una cuenta de 3 segundos.
- Para saltear, la app te pregunta "¿Qué querés saltear?": solo esa serie o Saltar todo el ejercicio. Lo salteado queda registrado como omitido.
- Si ves "Sin señal GPS", esa serie se guarda sin distancia.
- Para terminar la sesión, deslizá en "Deslizá para finalizar" hasta el final.
- Para cancelar la sesión completa, mantené presionado el botón de cancelar.

Si te quedás sin conexión, la app sigue guardando en el celular y sincroniza cuando vuelve la señal. Al terminar ves "¡Sesión completada!" y podés tocar Ver comparación con lo planificado.

En una sesión presencial además ves:
- El mapa con tu recorrido y tu posición en vivo. Ahí te ves solo a vos: no ves la ubicación del entrenador ni la de tus compañeros.
- Avisos del entrenador, como "El entrenador finalizó la sesión", que la cierra para todos.
- Mensajes, el chat de la sesión.

Si te desconectás ves "Sin conexión — guardando localmente" y la app reintenta sola ("Reconectando…").
</section>
<section id="entrenar-mensajes-en-vivo" area="entrenar" title="Chat de la sesión presencial en vivo" role="both" source="app/training-session-live.jsx, app/trainer-session-live.jsx">
Durante una sesión presencial en vivo hay un chat: tocá Mensajes. Solo existe mientras la sesión está en curso y solo lo ven los participantes de esa sesión.

- Como corredor, cada mensaje va a una sola persona: elegí el destinatario entre Entrenador o un compañero conectado a la sesión.
- Como entrenador, podés mandarlo a Todos o elegir uno o varios corredores.
- Cada mensaje tiene un tipo: Info, Aviso o Alerta.
- Para contestar tocá Responder. Hay respuestas rápidas: Recibido, Necesito ayuda y Dale, ahí voy. La respuesta le llega solo a quien te escribió.
- Cada mensaje dice para quién es (Para todos, Para vos o el nombre del destinatario). Solo ves los mensajes que te mandaron a vos o a todos, y los que mandaste.

Los mensajes no se pueden borrar ni editar. Podés ocultar una conversación para que ocupe menos lugar y volver a mostrarla. Fuera de las sesiones presenciales en vivo, Paceron no tiene chat.
</section>
<section id="entrenar-seguridad" area="entrenar" title="Si te perdés o tenés una emergencia mientras entrenás" role="both" source="app/training-session-live.jsx">
Paceron no tiene botón de emergencia ni avisa a nadie automáticamente si te pasa algo.

- En una sesión presencial en vivo, tocá Mensajes y escribile a tu entrenador. Podés elegir el tipo Alerta o usar la respuesta rápida Necesito ayuda. El entrenador ve en su mapa la posición en vivo de cada corredor conectado, así que te puede ubicar.
- En un entrenamiento que no es presencial, nadie ve tu ubicación en vivo. La app solo guarda tu recorrido con el GPS.
- Ante una emergencia real llamá al 911.

Paceron no presta servicios médicos ni de seguridad y no reemplaza la atención médica, como dicen los Términos y Condiciones.
</section>

<section id="entrenar-registro" area="entrenar" title="Revisar, corregir o cargar a mano una sesión" role="runner" source="app/(tabs)/training-session-review.jsx">
Desde el día en Entrenamientos tocá Registro de Sesión. Ahí ves cada ejercicio con sus series.
- Revisión: tocá una serie para ver y editar sus datos. Tocá el lápiz para modificar Tiempo total y Tiempo activo (formato mm:ss, por ejemplo 3:30), Distancia en metros y fecha y hora de inicio y fin. Tocá Guardar serie.
- Ingreso manual: si la sesión no se registró con la app o le faltan series, cargá los datos de las series que faltan y se guardan.
- Anotaciones: escribí notas por serie o por ejercicio. Con el micrófono podés dictarlas o escucharlas en voz alta.
- Si la serie tiene GPS, ves el mapa con el recorrido.

Usá Guardar ejercicio o Guardar todo para guardar. Una serie salteada no tiene valores para editar. Si salís con cambios sin guardar, la app te avisa.
</section>
<section id="entrenar-otras-apps" area="entrenar" title="Paceron con otras apps y con smartwatch (Strava, reloj)" role="both" source="app/(tabs)/training-session/index.jsx">
Paceron no se conecta con otras apps: no tiene integración con Strava, Apple Salud ni Google Fit. No podés importar entrenamientos desde esas apps ni exportarlos hacia ellas.

Paceron se puede usar con un smartwatch. La ayuda todavía no tiene más detalles sobre cómo hacerlo.

Los entrenamientos se registran con la app de Paceron en el celular, que mide tiempo y distancia con el GPS. Si entrenaste sin la app, podés cargar la sesión a mano: en Entrenamientos abrí el día y tocá Registro de Sesión. Lo único que se exporta es un plan de entrenamiento, en PDF, desde el catálogo del entrenador.
</section>

<section id="entrenar-comparacion" area="entrenar" title="Comparar lo realizado con lo planificado" role="runner" source="app/(tabs)/training-comparison/index.jsx, app/(tabs)/training-comparison/session.jsx">
Hay dos comparaciones:
- De una sesión: al terminar un entrenamiento, o desde Registro de Sesión, tocá Ver comparación con lo planificado. Ves cada ejercicio con lo planificado al lado de lo realizado (tiempo, distancia y ritmo), y marca lo que quedó fuera del plan o no aplica.
- De un período: en Entrenamientos, pestaña Historial, tocá Comparar entrenamientos. Elegí Desde, Hasta, Equipo y Tipo y tocá Comparar. El rango puede ser de hasta 366 días y Hasta no puede ser posterior a hoy. Ves las sesiones planificadas, cuántas tuvieron actividad, el cumplimiento promedio y un gráfico de cumplimiento por sesión.

Las dos se pueden exportar en CSV o en PDF con los botones de exportación.
</section>

<section id="entrenar-sesion-presencial-entrenador" area="entrenar" title="Dirigir una sesión presencial" role="trainer" source="app/(tabs)/trainer-session-pre-start.jsx, app/trainer-session-live.jsx, app/(tabs)/trainer-session-review.jsx">
1. En Entrenamientos (o en el calendario del grupo) abrí el día de la sesión presencial y tocá el botón para ir a la sesión.
2. En la pantalla previa ves la lista de participantes del grupo y podés buscar a alguien. Tocá Play para abrir la sesión: desde ese momento tus corredores pueden iniciarla. Si saliste y volvés, el botón dice Reanudar sesión. Te pide permiso de ubicación para mostrar tu posición en el mapa.
3. Durante la sesión ves arriba un mapa con la posición en vivo de todos los corredores conectados, cada uno con su foto o iniciales y un color propio, y la tuya en color ámbar. Tocá a un corredor en el mapa para ver cómo va. Abajo tenés:
- Participantes: el estado de cada corredor (Sin unirse, Conectando…, En curso, Pausado, Completado, Interrumpido o Sin conexión) y en qué ejercicio y serie está. Vos aparecés aparte, como Entrenador.
- Registros: lo que van registrando.
- Mensajes: el chat de la sesión, para todos o para algunos corredores.
- Asistencia.
4. Para terminar, deslizá en "Deslizá para finalizar la sesión" y confirmá. Se cierra para todos los corredores; si alguno no terminó, te pregunta si querés finalizar igual.
5. Después ves la revisión con "Sesión finalizada" y los registros de cada participante.

Abrir y dirigir la sesión solo funciona en la app del celular.
</section>

<section id="entrenar-ver-registros" area="entrenar" title="Ver lo que registraron tus corredores" role="trainer" source="app/(tabs)/training-session-review.jsx">
En Entrenamientos, o en el calendario de un grupo, abrí un día que ya tenga entrenamiento y tocá Ver registros. Elegí el corredor y vas a ver su Registro de Sesión: cada ejercicio con las series que hizo, tiempos, distancias, recorrido GPS y sus anotaciones. Para las sesiones presenciales que dirigiste, tocá Ver sesión para abrir la revisión con todos los participantes.

Para ver el rendimiento acumulado del equipo, usá la pestaña Rendimiento del equipo.
</section>

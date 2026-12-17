<area id="equipos" title="Equipos">
Un equipo junta a un entrenador con sus corredores. El entrenador lo crea, le pone nombre, nivel, requisitos, ubicación y, si quiere, una cuota mensual; decide si aparece en la búsqueda y si acepta solicitudes o es solo por invitación. Los corredores entran de dos formas: buscando el equipo y mandando una solicitud que el entrenador acepta, o aceptando una invitación que el entrenador les manda por email. Dentro del equipo hay pestañas: Corredores, Grupos, Leaderboard, Competencias y Rendimiento. Todo equipo tiene un grupo por defecto donde cae cada corredor sin grupo asignado. Un corredor puede estar en varios equipos a la vez, y cada uno tiene su propia cuota, sus grupos y su calendario. Las solicitudes e invitaciones pendientes se ven en Notificaciones.
</area>

<section id="equipos-lista" area="equipos" title="Ver tus equipos" role="both" source="app/(tabs)/teams/index.jsx">
Entrá a Equipos desde el menú. Ahí ves Mis equipos:
- Como corredor, la lista "Equipos en los que participás" y el botón Buscar equipos.
- Como entrenador, la lista "Equipos que administrás" y el botón Crear equipo.

Crear equipos es una función del perfil de entrenador. Si solo tenés el perfil de corredor y querés armar tu propio equipo, primero activá el perfil de entrenador desde Mi perfil tocando Volverse Entrenador; después vas a ver Crear equipo en Equipos.

Tocá un equipo para entrar a su detalle. Si tenés los dos perfiles y no ves un equipo, cambiá de perfil: los equipos que administrás aparecen con el perfil de entrenador y en los que participás, con el de corredor.
</section>

<section id="equipos-buscar-unirse" area="equipos" title="Buscar un equipo y pedir unirte" role="runner" source="app/(tabs)/teams/search.jsx">
Para sumarte a un equipo:
1. Entrá a Equipos y tocá Buscar equipos.
2. Buscá por nombre o tocá Mostrar filtros avanzados para filtrar por Nivel (Amateur, Semi-profesional o Profesional), País, Provincia y Localidad.
3. En el equipo que te interese tocá Ver detalle del equipo. Ahí ves el entrenador, la mensualidad, si acepta solicitudes y, si el equipo lo permite, sus grupos y corredores.
4. Tocá Solicitar unirme y confirmá.

Si el equipo tiene cuota, te avisa "Este equipo tiene cuota": no se te cobra nada al pedir unirte. Cuando el entrenador acepte tu solicitud, vas a poder pagar la primera cuota desde el equipo.

Si el equipo dice "Solo por invitación", no acepta solicitudes: el entrenador te tiene que invitar. Tu solicitud queda pendiente hasta que el entrenador la acepte o la rechace. La ves, y la podés cancelar, en Notificaciones, en Mis solicitudes enviadas.
</section>

<section id="equipos-invitaciones-recibidas" area="equipos" title="Aceptar una invitación a un equipo" role="runner" source="app/(tabs)/notifications.jsx, app/invitations.jsx">
Cuando un entrenador te invita, la invitación aparece en Notificaciones, en Invitaciones recibidas. Tocá Aceptar invitación para entrar al equipo o Rechazar si no te interesa.

Si el equipo cobra cuota, la invitación lo muestra con el monto por mes y la aclaración de que se paga al aceptar. Al aceptar ves "Te uniste al equipo. Completá el primer pago para activar tu membresía" y la app te lleva a Mi cuota para pagar.

Si no querés que los entrenadores te inviten, desactivá "Permitir invitaciones a equipos" en Ajustes.
</section>

<section id="equipos-notificaciones" area="equipos" title="Pantalla de Notificaciones" role="both" source="app/(tabs)/notifications.jsx">
En Notificaciones se juntan las solicitudes y las invitaciones de equipos. Lo que ves depende del perfil activo:
- Como corredor: Mis solicitudes enviadas (los equipos a los que pediste unirte, que podés cancelar) e Invitaciones recibidas (para aceptar o rechazar).
- Como entrenador: Solicitudes pendientes, con los corredores que pidieron unirse a tus equipos, cada una con Aceptar y Rechazar.

Cada bloque se puede plegar y desplegar. Si está vacío, no tenés nada pendiente.
</section>

<section id="equipos-crear" area="equipos" title="Crear un equipo" role="trainer" source="app/(tabs)/teams/create.jsx">
Con el perfil de entrenador, entrá a Equipos y tocá Crear equipo. Son tres pasos:
1. Datos del equipo: Nombre del equipo, Descripción (opcional), Nivel del equipo, Máx. de integrantes, Requerimientos de entrada al equipo (por ejemplo ritmo promedio o experiencia previa), Ubicación del equipo y Cuota mensual por corredor (opcional). Dejá la cuota vacía si el equipo es gratis; si cobrás, hay un mínimo y necesitás tu cuenta de Mercado Pago conectada.
2. Grupos del equipo: opcional, podés crear grupos ahora o más adelante. El grupo por defecto se crea solo con el equipo.
3. Invitar corredores: agregá los emails de los corredores a invitar. También es opcional.

Al terminar ves "Equipo creado". Cuántos equipos podés tener y cuántos integrantes por equipo depende de tu tier; si necesitás más, mejorá el tier desde Mi perfil.
</section>

<section id="equipos-editar" area="equipos" title="Editar o eliminar un equipo" role="trainer" source="app/(tabs)/teams/[teamId]/edit.jsx">
Entrá al equipo y tocá Editar equipo. Podés cambiar los mismos datos de la creación (nombre, descripción, nivel, máximo de integrantes, requisitos, ubicación y cuota) y tres opciones:
- Mostrar los grupos a los corredores: los corredores van a ver a qué grupo pertenece cada compañero. La gestión de grupos sigue siendo solo tuya.
- Visible en búsqueda: el equipo aparece cuando un corredor busca equipos.
- Acepta solicitudes de ingreso: si la apagás, el equipo puede seguir apareciendo en la búsqueda pero nadie puede pedir unirse; queda solo por invitación.

Tocá Guardar cambios. Para cambiar el ícono del equipo tocá la imagen del equipo en su detalle (hasta 5 MB).

Para eliminarlo, en el detalle del equipo tocá Eliminar equipo y confirmá. Solo el dueño del equipo puede eliminarlo.
</section>

<section id="equipos-invitar" area="equipos" title="Invitar corredores a tu equipo" role="trainer" source="app/(tabs)/teams/[teamId]/invite.jsx">
Entrá al equipo y tocá Invitar corredor. Escribí el email del corredor y confirmá; vas a ver "Invitación enviada". También podés abrir la pantalla Invitar corredores para cargar varios emails en la lista Corredores a invitar y mandarlos juntos.

El corredor recibe la invitación en sus Notificaciones y la acepta o la rechaza. Si el corredor desactivó las invitaciones en sus ajustes, no lo vas a poder invitar. Si alguna no sale, te avisa "Algunas invitaciones no se pudieron enviar".
</section>

<section id="equipos-solicitudes" area="equipos" title="Aceptar o rechazar solicitudes de ingreso" role="trainer" source="app/(tabs)/teams/[teamId]/index.jsx">
Cuando un corredor pide unirse a tu equipo, la solicitud aparece en Notificaciones, en Solicitudes pendientes, y también dentro del equipo: la pestaña Corredores muestra una marca y el dueño ve las solicitudes arriba de la lista. Tocá Aceptar o Rechazar en cada una.

Al aceptarlo, el corredor entra al grupo por defecto. Si el equipo cobra cuota, el corredor tiene que completar el primer pago desde el equipo para activar su membresía. Si no querés recibir más solicitudes, apagá Acepta solicitudes de ingreso en Editar equipo.
</section>

<section id="equipos-detalle-corredor" area="equipos" title="Qué ves dentro de un equipo como corredor" role="runner" source="app/(tabs)/teams/[teamId]/index.jsx">
Al entrar a un equipo del que formás parte ves:
- Sobre el equipo: la descripción, el entrenador a cargo y los requisitos de pertenencia.
- Si el equipo cobra cuota, un aviso con tu próxima cuota y el botón para pagar.
- La pestaña Corredores, con tus compañeros; podés buscarlos por nombre.
- La pestaña Grupos, solo si el entrenador decidió mostrar los grupos a los corredores.
- Las pestañas Leaderboard, Competencias y Rendimiento.

Si estás en un grupo que no es el de por defecto, podés tocar Salir del grupo y volvés al grupo por defecto del equipo.
</section>

<section id="equipos-gestion-corredores" area="equipos" title="Gestionar los corredores de tu equipo" role="trainer" source="app/(tabs)/teams/[teamId]/index.jsx">
En el equipo, la pestaña Corredores lista a todos los integrantes. Podés buscar por nombre o mail y filtrar por grupo. Cada corredor muestra el estado de su membresía: Activo, Vencido (debe cuotas) o En prueba.

Tocá un corredor para ver su detalle: estado de membresía, antigüedad en el equipo, grupo, teléfono, ubicación y fecha de nacimiento. Desde Más opciones de cada corredor podés:
- Mover de grupo: elegí el grupo nuevo.
- Sacar del equipo: lo quita del equipo después de confirmar.
</section>

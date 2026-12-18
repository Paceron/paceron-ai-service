<area id="asistencia" title="Asistencia a sesiones presenciales">
La asistencia se toma en las sesiones presenciales, que son los días del calendario de un grupo marcados como presenciales, con horario y lugar. Hay dos formas de registrarla. El corredor escanea con la cámara del celular el código QR de la sesión que le muestra o le comparte el entrenador. El entrenador también puede cargarla o corregirla a mano desde la pantalla Asistencia, o desde la sesión en vivo. Solo se toma asistencia en sesiones presenciales que no estén canceladas, y solo de corredores que estaban en ese grupo en la fecha de la sesión. En un entrenamiento que no es presencial no hay asistencia. La asistencia cuenta para algunos logros (como Primer día en equipo) y para el leaderboard de asistencias, y en el Inicio del entrenador una sesión se considera realizada cuando tiene al menos una asistencia.
</area>

<section id="asistencia-qr-corredor" area="asistencia" title="Registrar tu asistencia con el QR" role="runner" source="app/attendance/register.jsx">
1. Con el perfil de corredor, en la app del celular, abrí Registrar asistencia en el menú. También está en la pantalla previa de una sesión presencial.
2. La primera vez la app pide permiso para usar la cámara. Si lo negaste, tocá Abrir los ajustes del sistema y habilitalo.
3. Apuntá la cámara al QR de la sesión que te muestra o te mandó tu entrenador.
4. Si sale bien ves "Asistencia registrada".

Solo podés registrar asistencia en una sesión presencial de tu grupo; si no sos del grupo de esa sesión, no se registra. Otros mensajes posibles: "Esta asistencia ya estaba registrada", "El QR no es válido" (pedile el QR de la sesión correcta), "No pertenecés a este equipo" o "La sesión ya no existe".

Escanear el QR solo funciona en la app del celular, no en la web. Si estás con el perfil de entrenador, cambiá al de corredor para escanear.
</section>

<section id="asistencia-gestion" area="asistencia" title="Tomar y corregir la asistencia" role="trainer" source="app/(tabs)/attendance.jsx">
Con el perfil de entrenador entrá a Asistencia:
1. Elegí el equipo, el grupo y la sesión presencial. Solo aparecen las sesiones presenciales del grupo.
2. Ves la lista de corredores del grupo en esa fecha. Tocá a cada corredor para marcar o desmarcar su asistencia. Podés filtrar por nombre y ordenar alfabéticamente.
3. Tocá Actualizar la asistencia de la sesión para recargar lo que registraron con el QR.

Para que se registren solos, tocá Código QR. Se abre el QR de asistencia de la sesión y podés:
- mostrarlo en pantalla para que lo escaneen;
- Descargar el QR como PDF;
- Compartir el QR como archivo;
- mandar un aviso por WhatsApp. El PDF no va adjunto, porque WhatsApp no permite mandar archivos por enlace.

Para borrar una asistencia cargada, usá Eliminar asistencia. Solo el entrenador del equipo puede cargar, corregir o borrar asistencias; si ves "No administrás ese equipo", estás en un equipo que no es tuyo. También podés tomar asistencia durante la sesión en vivo, desde Asistencia.
</section>

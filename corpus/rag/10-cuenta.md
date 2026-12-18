<area id="cuenta" title="Cuenta, perfil y ajustes">
Todo lo que tiene que ver con tu cuenta de Paceron: crearla, entrar, recuperar la contraseña, ver y editar tus datos personales, cambiar la foto, los ajustes de la app y dar de baja la cuenta. Se usa igual siendo corredor o entrenador. Tus datos están en Mi perfil, que abrís desde el menú (en el celular, el menú lateral; en la web, tocando tu avatar arriba a la derecha y después Ver perfil). Los ajustes de tema, invitaciones a equipos y los términos están en Ajustes, que también está en ese menú. Desde el mismo menú cerrás sesión con Cerrar sesión. Para usar Paceron tenés que ser mayor de 18 años y aceptar los Términos y Condiciones al registrarte.
</area>

<section id="cuenta-registro" area="cuenta" title="Crear una cuenta e iniciar sesión" role="both" source="app/register.jsx, app/login.jsx">
Para crear tu cuenta tocá Crear cuenta en la pantalla de ingreso y completá el formulario: Nombre, Apellidos, DNI, Email, Fecha de nacimiento (dd/mm/aaaa), Teléfono, Teléfono de contacto (opcional), tu ubicación, Contraseña y Confirmar contraseña. Tenés que marcar "Acepto los Términos y Condiciones"; podés leerlos tocando el enlace antes de aceptar. No se aceptan emails temporales o de un solo uso. El email y el DNI tienen que ser únicos: no podés crear una segunda cuenta con un email o un DNI que ya está registrado.

Toda cuenta nueva arranca con el perfil de corredor. Si querés ser entrenador, lo activás después desde Mi perfil.

Para entrar, abrí Iniciar sesión, escribí tu email y tu contraseña y tocá Iniciar sesión. Si te aparece "El email o la contraseña son incorrectos", revisá que el email esté bien escrito o recuperá la contraseña con ¿Olvidaste tu contraseña?. Una cuenta dada de baja no puede iniciar sesión. Si probás muchas veces seguidas, la app te pide que esperes un rato antes de volver a intentar.
</section>

<section id="cuenta-contrasena" area="cuenta" title="Recuperar o cambiar la contraseña" role="both" source="app/forgot-password.jsx, app/reset-password.jsx">
Si te olvidaste la contraseña:
1. En la pantalla de Iniciar sesión tocá ¿Olvidaste tu contraseña?.
2. Escribí tu email y tocá Enviar código. Si el email está registrado, te llega un código de 6 dígitos. El código vale 10 minutos.
3. Ingresá el código, escribí la Nueva contraseña, repetila en Confirmar contraseña y tocá Restablecer contraseña.
4. Cuando veas "¡Contraseña actualizada!", ya podés iniciar sesión con la nueva.

Si no te llegó el código o se te venció, tocá "¿No recibiste el código? Reenviar" y usá el último que te llegue.

Si sabés tu contraseña y la querés cambiar, entrá a Mi perfil, tocá Editar datos y buscá la parte Cambiar contraseña: completá tu contraseña actual, la Nueva contraseña y Confirmar nueva contraseña, y tocá Guardar contraseña. La nueva tiene que ser distinta de la actual. Cuando la cambiás te llega un aviso de que tu contraseña se actualizó.
</section>

<section id="cuenta-perfil" area="cuenta" title="Ver y editar tu perfil" role="both" source="app/(tabs)/profile/index.jsx, app/(tabs)/profile/edit.jsx">
En Mi perfil ves tu nombre, tu email, el estado de tu cuenta y tres tarjetas: Datos personales (nombre, apellido, email, DNI y fecha de nacimiento), Dirección (país, provincia, localidad, calle y altura) y Contacto (teléfono y teléfono de contacto).

Para cambiar algo tocá Editar datos, modificá los campos y tocá Guardar cambios. Si cambiás el email, te va a pedir tu contraseña actual. La dirección se elige con el selector de ubicación: buscá la dirección o marcala en el mapa.

Para poner o cambiar tu foto tocá la foto de perfil y elegí una imagen de tu galería. La imagen puede pesar hasta 5 MB; si la app no te deja elegirla, habilitá el acceso a tus fotos en los permisos del celular.

El estado de la cuenta puede ser Activo, Inactivo, En pausa, Bloqueado o Suspendido.
</section>

<section id="cuenta-ajustes" area="cuenta" title="Ajustes de la app" role="both" source="app/(tabs)/settings.jsx">
En Ajustes tenés tres bloques:
- Apariencia: elegí el Tema predeterminado (claro u oscuro). Se aplica en ese dispositivo y queda guardado para cuando entres desde uno nuevo; no cambia el tema que ya elegiste en tus otros dispositivos. También podés cambiar el tema rápido desde la opción Tema del menú.
- Notificaciones: la opción "Permitir invitaciones a equipos". Si la desactivás, los entrenadores no van a poder invitarte a un equipo (igual podés pedir unirte vos).
- Legal: abrí Términos y condiciones para leerlos.
</section>

<section id="cuenta-baja" area="cuenta" title="Dar de baja la cuenta" role="both" source="app/(tabs)/profile/index.jsx">
Para dar de baja tu cuenta entrá a Mi perfil, bajá hasta Zona de peligro y tocá Borrar cuenta. Se abre Confirmar baja de cuenta: para confirmar tenés que escribir tu email tal cual está en tu cuenta y tocar Confirmar baja. Hasta que el email no coincida, el botón no se habilita.

La baja desactiva tu cuenta y cierra tu sesión, y te llega un email de despedida. Con la cuenta dada de baja ya no podés iniciar sesión. La app aclara que podés solicitar la reactivación más adelante.

Si sos entrenador y solo querés dejar de serlo, no hace falta borrar la cuenta: en la misma Zona de peligro está Dar de baja perfil de entrenador, que te deja solo con el perfil de corredor.
</section>

<section id="cuenta-app-web" area="cuenta" title="App del celular y versión web" role="both" source="app/(tabs)/index.jsx, app/(tabs)/index.web.jsx">
Paceron se usa desde la app del celular o desde la web, con la misma cuenta. Casi todo funciona en los dos, pero hay cosas que solo se pueden hacer en la app del celular porque usan el GPS o la cámara:
- iniciar y registrar un entrenamiento en vivo;
- correr el intento de una competencia por trayectoria;
- registrar asistencia escaneando el QR de la sesión.

Si intentás hacerlo desde la web, vas a ver un aviso de que esa función es de la app. Lo que registraste en el celular después lo ves y lo editás también desde la web.

En el celular el menú está en el ícono de menú arriba; en la web, las secciones están en la barra superior y las opciones de tu cuenta en tu avatar.
</section>
<section id="cuenta-acerca-de-paceron" area="cuenta" title="Sobre Paceron: quién la hizo, dónde descargarla y contacto" role="both" source="app/(tabs)/settings.jsx">
Paceron fue desarrollada por el equipo Paceron como Proyecto Final de la carrera de Ingeniería en Sistemas de Información de la Universidad Tecnológica Nacional, Facultad Regional Córdoba (UTN FRC).

Por ahora la app está en período de evaluación, así que todavía no se puede descargar libremente. Más adelante va a estar en la Play Store con el nombre Paceron.

Para reportar errores (bugs), mandar sugerencias o hacer consultas sobre la app, escribí a paceron.app@gmail.com.
</section>

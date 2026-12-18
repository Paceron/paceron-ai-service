<area id="pagos" title="Pagos, cobros y tiers">
En Paceron se paga con Mercado Pago. Hay dos tipos de pagos. La cuota del equipo: si un equipo cobra mensualidad, cada corredor la paga desde la app y el dinero va a la cuenta de Mercado Pago del entrenador, descontada la comisión de Paceron, que se divide automáticamente. La cuota del tier: el entrenador elige un tier (Base, Medio o Premium) que define cuántos equipos y corredores puede tener; los tiers pagos se abonan todos los meses. Todo se sigue en Finanzas: el corredor ve su historial de pagos y próximos vencimientos; el entrenador además ve lo que cobró por equipo y mes. Paceron es un intermediario tecnológico: los acuerdos de pago entre corredor y entrenador son entre ellos.
</area>

<section id="pagos-cuota-corredor" area="pagos" title="Pagar la cuota de tu equipo" role="runner" source="app/(tabs)/teams/[teamId]/subscription.jsx, app/checkout.jsx">
Si tu equipo cobra cuota, la pagás así:
1. Entrá al equipo. Arriba vas a ver el aviso con tu cuota y el botón para pagar. También podés pagar desde la tarjeta "Tenés cuotas vencidas" o "Cuotas por vencer" del Inicio, o desde Finanzas.
2. Se abre Mi cuota. Tocá Completar primer pago (si recién entraste) o Pagar cuota.
3. Se abre el checkout de Mercado Pago. Completá el pago ahí.
4. Al volver ves "Tu pago fue recibido". Puede tardar unos segundos en confirmarse ("Confirmando pago…").

En Mi cuota ves si tu membresía está activa, la Próxima cuota con su vencimiento y las cuotas pagadas. El pago va a la cuenta de Mercado Pago del entrenador del equipo.

Al unirte a un equipo con cuota no se te cobra nada hasta que el entrenador te acepta; después tenés que completar el primer pago para activar tu membresía. La primera cuota vence el día que entrás al equipo y las siguientes vencen una vez por mes desde esa fecha. Si una cuota pasa su vencimiento sin pagarse, queda vencida y tu membresía figura como Vencido. Si dice "No pudimos iniciar el pago", puede que el equipo todavía no esté listo para cobrar, por ejemplo porque el entrenador no tiene conectada su cuenta de Mercado Pago: probá de nuevo en un rato y, si sigue, avisale a tu entrenador. Si el equipo no tiene cuota mensual, tu membresía no requiere ningún pago.
</section>

<section id="pagos-finanzas" area="pagos" title="Historial de pagos y comprobantes" role="both" source="app/(tabs)/profile/payments.jsx">
Entrá a Finanzas desde el menú. Ahí está el Historial de pagos con todos tus pagos: las cuotas que les pagaste a tus entrenadores y, si sos entrenador, las cuotas de tu tier. Cada pago muestra su estado. Podés filtrar por tipo y por estado del pago, y usar Cargar más.

De los pagos aprobados podés descargar el comprobante en PDF. En Próximos vencimientos ves las cuotas que tenés por pagar y sus fechas.

El historial lista todos los intentos de pago. Una cuota que se rechazó y después se pagó no cuenta como rechazada.
</section>

<section id="pagos-cobros-entrenador" area="pagos" title="Cobrar la cuota a tus corredores" role="trainer" source="app/(tabs)/profile/payments.jsx, app/(tabs)/teams/[teamId]/edit.jsx">
Para cobrar necesitás tu cuenta de Mercado Pago conectada; se conecta al activar el perfil de entrenador y su estado (Conectada o No conectada) aparece en Mi perfil.

1. Al crear el equipo, o en Editar equipo, cargá la Cuota mensual por corredor. Vacía significa equipo gratis. Si cobrás, el mínimo es de $20.000 por mes.
2. Cada corredor que entra completa el primer pago desde el equipo y después paga cada mes. El pago se divide automáticamente entre vos y Paceron.
3. En la pestaña Corredores del equipo ves el estado de cada uno: Activo, Vencido o En prueba.

Cuánto ganás depende de cuántos corredores te paguen y de la cuota de cada equipo. Por cada cuota recibís el monto bruto (lo que paga el corredor) menos la comisión de Paceron, que es el 5% del bruto: eso es el Monto neto. Ese monto no contempla impuestos, retenciones ni comisiones de procesamiento de pagos. Paceron no hace facturación: solo gestiona el cobro de las cuotas por Mercado Pago; las facturas, si corresponden, son cosa tuya.

En Finanzas, con el perfil de entrenador, tenés dos pestañas:
- Cobros: Números mensuales (Monto cobrado en el mes actual y Variación respecto al mes anterior), Adeudado y rechazado del período elegido (Adeudado y Monto rechazado), el gráfico Ingresos por mes con lo cobrado y lo adeudado de cada mes (con Ver los 6 meses anteriores o siguientes), Cobros por equipo y Por cobrar este mes, dividido en A vencer y Vencidos, con el corredor y el equipo de cada cuota. Abajo está el listado de cobros, que filtrás por Corredor, Equipo, Desde, Hasta, Tipo y Estado; cada cobro muestra el Monto y el Monto neto.
- Pagos: lo que pagaste vos, incluidas las cuotas de tu tier de entrenador.

En el Inicio del entrenador también ves lo Cobrado (ya descontada la comisión de Paceron) y lo Adeudado del período.
</section>

<section id="pagos-tiers" area="pagos" title="Tiers del entrenador: mejorar o cambiar" role="trainer" source="app/(tabs)/profile/tier-upgrade.jsx">
La pantalla de tiers describe así cada uno:
- Base: 1 equipo de hasta 10 integrantes. Es el que tenés al activar el perfil de entrenador.
- Medio: 5 equipos y hasta 60 corredores, con consultas de IA sobre tus equipos.
- Premium: 10 equipos y hasta 100 corredores, con acceso a todos los servicios de IA.

En la práctica, el tier pone el tope de integrantes de cada equipo: al crear o editar un equipo, el Máx. de integrantes puede ser hasta 10 con Base, 25 con Medio y 50 con Premium.

Para cambiarlo, con el perfil de entrenador entrá a Mi perfil. En Configuración de Membresía ves tu Tier Actual y tocá MEJORAR TIER (o cambiar tier). Elegí el tier con Mejorar o Seleccionar. Si es pago, se abre el checkout de Mercado Pago; al pagar ves "Tu pago fue recibido". Los tiers pagos se pagan todos los meses: en Configuración de Membresía ves la Próxima Cuota con su vencimiento y el botón Pagar cuota.

Si dejaste un pago a medias, ves "Tenés un pago pendiente": podés pagarlo o tocar Cancelar cambio de tier para elegir otro. Bajar a un tier menor pide confirmación, porque reduce tus funcionalidades.

El tier Base es gratis. Un tier pago recién se activa cuando pagás su primera cuota; hasta entonces seguís con el que tenías. No podés cambiar de tier mientras tengas el primer pago pendiente o cuotas vencidas sin pagar: primero pagalas o cancelá el cambio pendiente. Los tiers son solo para el perfil de entrenador; el perfil de corredor no tiene tiers.
</section>

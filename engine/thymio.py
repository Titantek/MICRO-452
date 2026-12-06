"""Thymio connection through tdmclient (Thymio Suite / Thymio Device Manager must be running).

connect_thymio() returns (client, node); the other functions take them as arguments.
"""

import asyncio

THYMIO_VARIABLES = {"prox.horizontal", "prox.ground.delta", "motor.left.speed", "motor.right.speed"}


# Aseba program loaded on the robot: switches the LEDs on the top of the Thymio off (RGB top light,
# ring of 8 orange LEDs, button LEDs), so they do not shine on / around the ArUco marker. It also
# replaces the default behaviour program, which would otherwise keep changing the top colour.
LEDS_OFF_PROGRAM = """
call leds.top(0, 0, 0)
call leds.circle(0, 0, 0, 0, 0, 0, 0, 0)
call leds.buttons(0, 0, 0, 0)
"""


async def top_leds_off(node):
    """Turn the LEDs on the top of the Thymio off (loads LEDS_OFF_PROGRAM on the robot)."""
    error = await node.compile(LEDS_OFF_PROGRAM)
    if error is None:
        error = await node.run()
    if error is not None:
        print(f"Warning: could not turn the Thymio top LEDs off: {error}")


async def connect_thymio(timeout=10.0, leds_off=True):
    """Connect to the first Thymio, lock it and start receiving its variables.
    leds_off: turn the LEDs on the top of the robot off (see top_leds_off)."""
    from tdmclient import ClientAsync
    client = ClientAsync()
    node = await client.wait_for_node(timeout=timeout)
    if node is None:
        raise RuntimeError("No Thymio found: is it on, and is Thymio Suite running?")
    await node.lock()
    if leds_off:
        await top_leds_off(node)
    await node.wait_for_variables(THYMIO_VARIABLES)
    return client, node


def poll(client):
    """Process the messages received from the robot (updates prox / wheel speeds)."""
    client.process_waiting_messages()


def read_prox(node):
    """Five front horizontal proximity sensors (far left .. far right)."""
    return list(node.var["prox.horizontal"][:5])


def _signed(value):
    """Thymio values can arrive as unsigned 16-bit numbers: 65535 = -1."""
    value = int(value)
    return value - 65536 if value > 32767 else value


def read_wheel_speeds(node):
    """Measured (left, right) wheel speeds in Thymio units (negative = backwards)."""
    return _signed(node.var["motor.left.speed"][0]), _signed(node.var["motor.right.speed"][0])


def read_ground(node):
    """Two ground sensors (left, right), prox.ground.delta: light reflected by the floor (ambient light
    removed). High on white paper, lower on dark floor, ~0 when nothing is below (robot lifted)."""
    return tuple(int(v) for v in node.var["prox.ground.delta"][:2])


async def set_motors(node, left, right):
    await node.set_variables({"motor.left.target": [int(left)], "motor.right.target": [int(right)]})


async def stop_motors(node):
    await set_motors(node, 0, 0)


async def close_thymio(node):
    try:
        await stop_motors(node)
    finally:
        await node.unlock()


async def wait(client, seconds):
    """Wait, while still processing the robot's messages (client None = plain sleep)."""
    if seconds <= 0:
        return
    if client is not None:
        await client.sleep(seconds)
    else:
        await asyncio.sleep(seconds)

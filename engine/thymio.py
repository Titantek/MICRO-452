"""Thymio connection through tdmclient (Thymio Suite / Thymio Device Manager must be running).

connect_thymio() returns (client, node); the other functions take them as arguments.
"""

import asyncio

THYMIO_VARIABLES = {"prox.horizontal", "motor.left.speed", "motor.right.speed"}


async def connect_thymio(timeout=10.0):
    """Connect to the first Thymio, lock it and start receiving its variables."""
    from tdmclient import ClientAsync
    client = ClientAsync()
    node = await client.wait_for_node(timeout=timeout)
    if node is None:
        raise RuntimeError("No Thymio found: is it on, and is Thymio Suite running?")
    await node.lock()
    await node.wait_for_variables(THYMIO_VARIABLES)
    return client, node


def poll(client):
    """Process the messages received from the robot (updates prox / wheel speeds)."""
    client.process_waiting_messages()


def read_prox(node):
    """Five front horizontal proximity sensors (far left .. far right)."""
    return list(node.var["prox.horizontal"][:5])


def read_wheel_speeds(node):
    """Measured (left, right) wheel speeds in Thymio units."""
    return node.var["motor.left.speed"][0], node.var["motor.right.speed"][0]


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

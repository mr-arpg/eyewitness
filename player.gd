extends KinematicBody

# ------------------
# CONSTANTES
# ------------------
const WALK_SPEED = 32.0
const SPRINT_SPEED = 24.0
const JUMP_VELOCITY = 4.8
const SENSITIVITY = 0.004
const BOB_FREQ = 2.4
const BOB_AMP = 0.08
const BASE_FOV = 90.0

# ------------------
# VARIÁVEIS
# ------------------
var speed = WALK_SPEED
var velocity = Vector3()
var t_bob = 0.0
var gravity = ProjectSettings.get_setting("physics/3d/default_gravity")

# ------------------
# NODES
# ------------------
onready var head = $Head
onready var camera = $Head/Camera
onready var sphere = get_parent().get_node("Esfera")

var sphere_radius = 5.0
var sphere_center = Vector3.ZERO

# ------------------
func _ready():
	Input.set_mouse_mode(Input.MOUSE_MODE_CAPTURED)
	camera.fov = BASE_FOV

	if sphere and sphere.mesh and sphere.mesh is SphereMesh:
		sphere_radius = sphere.mesh.radius
	sphere_center = sphere.global_transform.origin

# ------------------
func _unhandled_input(event):
	if event is InputEventMouseMotion:
		head.rotate_y(-event.relative.x * SENSITIVITY)
		camera.rotate_x(-event.relative.y * SENSITIVITY)
		camera.rotation.x = clamp(
			camera.rotation.x,
			deg2rad(-40),
			deg2rad(60)
		)

	elif event is InputEventMouseButton:
		if event.button_index == BUTTON_WHEEL_UP:
			camera.fov = clamp(camera.fov - 5, 70, 140)
		elif event.button_index == BUTTON_WHEEL_DOWN:
			camera.fov = clamp(camera.fov + 5, 70, 140)

# ------------------
func _physics_process(delta):
	var input_dir = Input.get_vector("move_left", "move_right", "move_up", "move_down")
	var movement_dir = (head.global_transform.basis.x * input_dir.x +
					   head.global_transform.basis.z * input_dir.y)
	movement_dir.y = 0
	movement_dir = movement_dir.normalized()

	var center_dir = (sphere_center - global_transform.origin).normalized()
	var direction = (movement_dir + center_dir * center_dir.dot(-movement_dir)).normalized()

	speed = SPRINT_SPEED if Input.is_action_pressed("sprint") else WALK_SPEED
	velocity.x = direction.x * speed
	velocity.z = direction.z * speed

	t_bob += delta * Vector3(velocity.x, 0, velocity.z).length()
	camera.translation = _headbob(t_bob)

	velocity = move_and_slide(velocity, Vector3.UP)

	_limit_inside_sphere()

# ------------------
func _limit_inside_sphere():
	var pos = global_transform.origin
	var dist = pos.distance_to(sphere_center)
	var margin = 0.25

	if dist > sphere_radius - margin:
		var dir = (pos - sphere_center).normalized()
		global_transform.origin = sphere_center + dir * (sphere_radius - margin)
		velocity = Vector3()

# ------------------
func _headbob(time):
	var pos = Vector3()
	pos.y = sin(time * BOB_FREQ) * BOB_AMP
	pos.x = cos(time * BOB_FREQ / 2.0) * BOB_AMP
	return pos

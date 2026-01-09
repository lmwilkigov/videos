"""
Nanochat Training Workshop - Detailed Visualisations
Module 3: Training Pipeline End-to-End

More detailed scenes that dig into specific concepts:
- Weight matrix updates
- Gradient flow visualisation
- Live training simulation
- Checkpoint and resume
- Memory optimisation

Run individual scenes with:
    manimgl training_details.py <SceneName>
"""

import sys
from pathlib import Path
# Add the videos directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from manim_imports_ext import *
from _2024.transformers.helpers import (
    Dial, MachineWithDials, WeightMatrix, NumericEmbedding,
    value_to_color, RandomizeMatrixEntries, NeuralNetwork
)

# Colours consistent with main file
NANOCHAT_BLUE = "#3B82F6"
NANOCHAT_RED = "#EF4444"
NANOCHAT_GREEN = "#10B981"
NANOCHAT_YELLOW = "#F59E0B"
NANOCHAT_PURPLE = "#8B5CF6"


# =============================================================================
# SCENE: Weight Matrix Update Visualisation
# =============================================================================

class WeightMatrixUpdateScene(InteractiveScene):
    """
    Shows how weights are updated during training:
    - Current weight matrix
    - Gradient matrix
    - Learning rate scaling
    - Updated weights
    """

    def construct(self):
        # Title
        title = Text("Weight Update: θ ← θ - lr × ∇L", font_size=42)
        title.to_edge(UP)
        self.add(title)

        # Create weight matrices
        self.show_weight_update()

    def show_weight_update(self):
        # Current weights
        weights = WeightMatrix(
            shape=(6, 8),
            value_range=(-2, 2),
            ellipses_row=None,
            ellipses_col=None,
        )
        weights.scale(0.8)
        weights_label = Text("θ (weights)", font_size=24)
        weights_label.next_to(weights, UP)
        weights_group = VGroup(weights, weights_label)
        weights_group.to_edge(LEFT, buff=0.5)

        # Gradient
        gradients = WeightMatrix(
            shape=(6, 8),
            value_range=(-0.5, 0.5),
            ellipses_row=None,
            ellipses_col=None,
            low_positive_color=BLUE_E,
            high_positive_color=BLUE_A,
            low_negative_color=RED_E,
            high_negative_color=RED_A,
        )
        gradients.scale(0.8)
        gradients_label = Text("∇L (gradient)", font_size=24)
        gradients_label.next_to(gradients, UP)
        gradients_group = VGroup(gradients, gradients_label)
        gradients_group.center()

        # Minus sign and lr
        minus = Tex("-", font_size=72)
        minus.next_to(weights_group, RIGHT, buff=0.3)

        lr_label = Tex(R"\eta \times", font_size=48)
        lr_label.next_to(minus, RIGHT, buff=0.2)

        gradients_group.next_to(lr_label, RIGHT, buff=0.3)

        self.play(
            FadeIn(weights_group),
        )
        self.wait()

        self.play(
            Write(minus),
            Write(lr_label),
            FadeIn(gradients_group),
        )
        self.wait()

        # Show the update
        equals = Tex("=", font_size=72)
        equals.next_to(gradients_group, RIGHT, buff=0.3)

        new_weights = WeightMatrix(
            shape=(6, 8),
            value_range=(-2, 2),
            ellipses_row=None,
            ellipses_col=None,
        )
        new_weights.scale(0.8)
        new_weights_label = Text("θ' (updated)", font_size=24)
        new_weights_label.next_to(new_weights, UP)
        new_weights_group = VGroup(new_weights, new_weights_label)
        new_weights_group.next_to(equals, RIGHT, buff=0.3)

        # Everything might be too wide, let's scale down
        full_equation = VGroup(
            weights_group, minus, lr_label, gradients_group, equals, new_weights_group
        )
        if full_equation.get_width() > 13:
            full_equation.scale_to_fit_width(13)
            full_equation.center()

        self.play(
            Write(equals),
            FadeIn(new_weights_group),
        )
        self.wait()

        # Animate the matrix values changing
        self.play(
            RandomizeMatrixEntries(new_weights),
            run_time=2,
        )
        self.wait(2)


# =============================================================================
# SCENE: Gradient Flow Through Network
# =============================================================================

class GradientFlowScene(InteractiveScene):
    """
    Visualises gradients flowing backward through the network
    during backpropagation.
    """

    def construct(self):
        # Title
        title = Text("Gradient Flow (Backpropagation)", font_size=42)
        title.to_edge(UP)
        self.add(title)

        # Create simple network
        self.create_network()

        # Show forward pass
        self.show_forward_pass()

        # Show backward pass
        self.show_backward_pass()

    def create_network(self):
        # Simple 4-layer network visualisation
        layers = VGroup()
        layer_sizes = [4, 6, 6, 2]

        for i, size in enumerate(layer_sizes):
            layer = VGroup(*[
                Circle(radius=0.15, stroke_color=WHITE, stroke_width=2)
                for _ in range(size)
            ])
            layer.arrange(DOWN, buff=0.2)
            layers.add(layer)

        layers.arrange(RIGHT, buff=1.5)
        layers.center().shift(0.5 * DOWN)

        # Add connections
        connections = VGroup()
        for l1, l2 in zip(layers[:-1], layers[1:]):
            for n1 in l1:
                for n2 in l2:
                    line = Line(
                        n1.get_center(),
                        n2.get_center(),
                        stroke_width=0.5,
                        stroke_opacity=0.3,
                    )
                    connections.add(line)

        # Labels
        labels = VGroup(
            Text("Input", font_size=20),
            Text("Hidden 1", font_size=20),
            Text("Hidden 2", font_size=20),
            Text("Output", font_size=20),
        )
        for label, layer in zip(labels, layers):
            label.next_to(layer, DOWN)

        self.play(
            FadeIn(connections),
            LaggedStartMap(FadeIn, layers, lag_ratio=0.2),
            LaggedStartMap(Write, labels, lag_ratio=0.2),
        )
        self.wait()

        self.layers = layers
        self.connections = connections
        self.labels = labels

    def show_forward_pass(self):
        layers = self.layers

        # Forward arrow
        forward_label = Text("Forward Pass", font_size=24, color=NANOCHAT_GREEN)
        forward_arrow = Arrow(LEFT, RIGHT, color=NANOCHAT_GREEN, stroke_width=4)
        forward_group = VGroup(forward_label, forward_arrow).arrange(DOWN, buff=0.1)
        forward_group.next_to(layers, UP, buff=0.3)

        self.play(
            Write(forward_label),
            GrowArrow(forward_arrow),
        )

        # Animate activation flowing through
        for layer in layers:
            self.play(
                layer.animate.set_fill(NANOCHAT_GREEN, 0.5),
                run_time=0.5,
            )

        self.wait()

        # Show loss at the end
        loss_box = Rectangle(
            width=1, height=0.5,
            fill_color=NANOCHAT_RED,
            fill_opacity=0.5,
            stroke_color=NANOCHAT_RED,
        )
        loss_box.next_to(layers[-1], RIGHT, buff=0.5)
        loss_label = Text("L", font_size=24, color=NANOCHAT_RED)
        loss_label.move_to(loss_box)

        self.play(
            FadeIn(loss_box),
            Write(loss_label),
        )
        self.wait()

        self.forward_group = forward_group
        self.loss_box = VGroup(loss_box, loss_label)

    def show_backward_pass(self):
        layers = self.layers
        forward_group = self.forward_group

        # Backward arrow
        backward_label = Text("Backward Pass", font_size=24, color=NANOCHAT_YELLOW)
        backward_arrow = Arrow(RIGHT, LEFT, color=NANOCHAT_YELLOW, stroke_width=4)
        backward_group = VGroup(backward_label, backward_arrow).arrange(DOWN, buff=0.1)
        backward_group.move_to(forward_group)

        self.play(
            FadeOut(forward_group),
            Write(backward_label),
            GrowArrow(backward_arrow),
        )

        # Animate gradients flowing backward
        for layer in reversed(layers):
            self.play(
                layer.animate.set_fill(NANOCHAT_YELLOW, 0.5).set_stroke(NANOCHAT_YELLOW),
                run_time=0.5,
            )

        self.wait()

        # Show gradient labels
        grad_labels = VGroup()
        for i, layer in enumerate(layers[1:]):
            grad = Tex(Rf"\nabla L_{i+1}", font_size=18, color=NANOCHAT_YELLOW)
            grad.next_to(layer, UP, buff=0.1)
            grad_labels.add(grad)

        self.play(LaggedStartMap(Write, grad_labels, lag_ratio=0.2))
        self.wait(2)


# =============================================================================
# SCENE: Live Training Simulation
# =============================================================================

class LiveTrainingSimScene(InteractiveScene):
    """
    Simulates a live training run with:
    - Loss curve updating in real-time
    - Step counter
    - Learning rate display
    - Model parameters (dials) changing
    """

    def construct(self):
        # Title
        title = Text("Training in Progress...", font_size=42)
        title.to_edge(UP)
        self.add(title)

        # Set up the dashboard
        self.setup_dashboard()

        # Run the simulation
        self.run_training_simulation()

    def setup_dashboard(self):
        # Loss plot (left side)
        loss_axes = Axes(
            x_range=[0, 100, 20],
            y_range=[0, 4, 1],
            x_length=5,
            y_length=3,
            axis_config={"include_tip": False},
        )
        loss_axes.to_edge(LEFT, buff=0.5).shift(0.5 * UP)

        loss_title = Text("Loss", font_size=24)
        loss_title.next_to(loss_axes, UP)

        # Stats panel (right side)
        stats = VGroup(
            VGroup(Text("Step:", font_size=24), Integer(0, font_size=24)).arrange(RIGHT),
            VGroup(Text("Loss:", font_size=24), DecimalNumber(3.5, num_decimal_places=4, font_size=24)).arrange(RIGHT),
            VGroup(Text("LR:", font_size=24), DecimalNumber(0.02, num_decimal_places=4, font_size=24)).arrange(RIGHT),
        )
        stats.arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        stats.to_edge(RIGHT, buff=1).shift(UP)

        # Model representation (dials)
        model = MachineWithDials(
            width=3,
            height=2,
            n_rows=3,
            n_cols=4,
            dial_config=dict(
                value_to_color_config=dict(
                    low_negative_color=NANOCHAT_BLUE,
                    high_negative_color=NANOCHAT_BLUE,
                    low_positive_color=NANOCHAT_RED,
                    high_positive_color=NANOCHAT_RED,
                )
            )
        )
        model.to_edge(RIGHT, buff=0.5).shift(2 * DOWN)
        model_label = Text("Model Parameters", font_size=20)
        model_label.next_to(model, UP)

        self.play(
            FadeIn(loss_axes),
            Write(loss_title),
            FadeIn(stats),
            FadeIn(model),
            Write(model_label),
        )
        self.wait()

        self.loss_axes = loss_axes
        self.stats = stats
        self.model = model

    def run_training_simulation(self):
        loss_axes = self.loss_axes
        stats = self.stats
        model = self.model

        step_display = stats[0][1]
        loss_display = stats[1][1]
        lr_display = stats[2][1]

        # Generate loss values
        def loss_fn(step):
            return 3.5 * np.exp(-step / 30) + 0.8 + 0.1 * np.random.randn()

        # Create loss curve points
        loss_points = []

        for step in range(100):
            loss = loss_fn(step)
            loss = max(loss, 0.75)
            loss_points.append(loss_axes.c2p(step, loss))

            # Update displays
            step_display.set_value(step)
            loss_display.set_value(loss)

            # LR schedule (warmdown after 60%)
            if step < 60:
                lr = 0.02
            else:
                lr = 0.02 * (1 - (step - 60) / 40)
            lr_display.set_value(lr)

            # Draw loss point
            if step > 0:
                line = Line(
                    loss_points[-2],
                    loss_points[-1],
                    stroke_color=NANOCHAT_BLUE,
                    stroke_width=2,
                )
                self.add(line)

            # Update model dials occasionally
            if step % 10 == 0 and step > 0:
                self.play(
                    model.random_change_animation(run_time=0.3, lag_factor=2),
                    run_time=0.3,
                )
            else:
                self.wait(0.05)

        # Final message
        done_text = Text("Training Complete!", font_size=36, color=NANOCHAT_GREEN)
        done_text.move_to(ORIGIN)

        self.play(Write(done_text))
        self.wait(2)


# =============================================================================
# SCENE: Checkpoint Visualisation
# =============================================================================

class CheckpointScene(InteractiveScene):
    """
    Visualises checkpointing and resuming training:
    - Saving model state
    - Saving optimiser state
    - Resuming from checkpoint
    """

    def construct(self):
        # Title
        title = Text("Checkpointing & Resume", font_size=42)
        title.to_edge(UP)
        self.add(title)

        # Show checkpoint structure
        self.show_checkpoint_structure()

        # Show save/load process
        self.show_save_load()

    def show_checkpoint_structure(self):
        # Checkpoint components
        components = VGroup(
            self.create_component_box("model.state_dict()", NANOCHAT_BLUE, "Weights & Biases"),
            self.create_component_box("optimizer.state_dict()", NANOCHAT_GREEN, "Momentum buffers"),
            self.create_component_box("step", NANOCHAT_YELLOW, "Current iteration"),
            self.create_component_box("loss", NANOCHAT_RED, "Validation loss"),
        )
        components.arrange(DOWN, buff=0.3)
        components.center()

        # Checkpoint file representation
        checkpoint_box = Rectangle(
            width=6, height=4.5,
            stroke_color=WHITE,
            stroke_width=2,
        )
        checkpoint_box.surround(components, buff=0.3)
        checkpoint_label = Text("checkpoint.pt", font_size=24, font="Menlo")
        checkpoint_label.next_to(checkpoint_box, UP)

        self.play(
            DrawBorderThenFill(checkpoint_box),
            Write(checkpoint_label),
        )
        self.play(
            LaggedStartMap(FadeIn, components, lag_ratio=0.3),
        )
        self.wait()

        self.checkpoint_box = VGroup(checkpoint_box, checkpoint_label, components)

    def create_component_box(self, name, color, desc):
        box = Rectangle(
            width=5, height=0.8,
            fill_color=color,
            fill_opacity=0.3,
            stroke_color=color,
        )
        name_text = Text(name, font_size=18, font="Menlo")
        name_text.move_to(box).shift(0.1 * UP)
        desc_text = Text(desc, font_size=14, color=GREY_B)
        desc_text.next_to(name_text, DOWN, buff=0.05)
        return VGroup(box, name_text, desc_text)

    def show_save_load(self):
        checkpoint_box = self.checkpoint_box

        # Move checkpoint to left
        self.play(
            checkpoint_box.animate.scale(0.6).to_edge(LEFT, buff=0.5),
        )

        # Show disk icon
        disk = SVGMobject("disk_icon")  # Would need actual icon
        # For now, use a simple representation
        disk = VGroup(
            Rectangle(width=1, height=0.8, fill_color=GREY_D, fill_opacity=1),
            Text("💾", font_size=36),
        )
        disk[1].move_to(disk[0])
        disk.next_to(checkpoint_box, DOWN, buff=0.3)

        save_arrow = Arrow(
            checkpoint_box.get_bottom(),
            disk.get_top(),
            color=NANOCHAT_GREEN,
        )
        save_label = Text("save", font_size=20, color=NANOCHAT_GREEN)
        save_label.next_to(save_arrow, RIGHT, buff=0.1)

        self.play(
            FadeIn(disk),
            GrowArrow(save_arrow),
            Write(save_label),
        )
        self.wait()

        # Show loading
        new_checkpoint = checkpoint_box.copy()
        new_checkpoint.to_edge(RIGHT, buff=0.5)

        load_arrow = Arrow(
            disk.get_top() + RIGHT,
            new_checkpoint.get_bottom(),
            color=NANOCHAT_YELLOW,
        )
        load_label = Text("load", font_size=20, color=NANOCHAT_YELLOW)
        load_label.next_to(load_arrow, LEFT, buff=0.1)

        self.play(
            GrowArrow(load_arrow),
            Write(load_label),
            TransformFromCopy(checkpoint_box, new_checkpoint),
        )
        self.wait()

        # Resume training text
        resume_text = Text("→ Resume training from step N", font_size=24, color=NANOCHAT_GREEN)
        resume_text.to_edge(DOWN)
        self.play(Write(resume_text))
        self.wait(2)


# =============================================================================
# SCENE: Batch Size vs Gradient Accumulation Trade-off
# =============================================================================

class BatchSizeTradeoffScene(InteractiveScene):
    """
    Shows the trade-off between batch size and gradient accumulation:
    - Memory constraints
    - Equivalent effective batch sizes
    - Pros and cons of each approach
    """

    def construct(self):
        # Title
        title = Text("Effective Batch Size", font_size=42)
        title.to_edge(UP)
        self.add(title)

        # Show the formula
        self.show_formula()

        # Show examples
        self.show_examples()

    def show_formula(self):
        formula = Tex(
            R"\text{Effective Batch} = \text{Device Batch} \times \text{Accum Steps} \times \text{GPUs}",
            font_size=32,
        )
        formula.center().shift(2 * UP)

        self.play(Write(formula))
        self.wait()

        self.formula = formula

    def show_examples(self):
        # Example configurations
        configs = [
            ("Single M3 Mac", "32", "8", "1", "256"),
            ("8× H100", "32", "1", "8", "256"),
            ("8× H100 (large)", "64", "1", "8", "512"),
        ]

        # Create table
        headers = ["Setup", "Device BS", "Accum", "GPUs", "Effective"]
        header_row = VGroup(*[
            Text(h, font_size=20) for h in headers
        ])
        header_row.arrange(RIGHT, buff=0.8)

        rows = VGroup(header_row)
        for config in configs:
            row = VGroup(*[
                Text(c, font_size=18) for c in config
            ])
            row.arrange(RIGHT, buff=0.8)
            for cell, header in zip(row, header_row):
                cell.align_to(header, LEFT)
            rows.add(row)

        rows.arrange(DOWN, buff=0.4, aligned_edge=LEFT)
        rows.center().shift(DOWN)

        # Animate
        self.play(Write(header_row))
        for row in rows[1:]:
            self.play(Write(row), run_time=0.8)
            self.wait(0.3)

        self.wait()

        # Highlight the insight
        insight = Text(
            "Same effective batch size, different memory requirements",
            font_size=24,
            color=NANOCHAT_YELLOW,
        )
        insight.to_edge(DOWN)

        self.play(Write(insight))
        self.wait(2)


# =============================================================================
# SCENE: Training Data Flow
# =============================================================================

class DataFlowScene(InteractiveScene):
    """
    Shows how data flows through the training pipeline:
    - DataLoader
    - Tokenisation
    - Batching
    - Forward/backward
    """

    def construct(self):
        # Title
        title = Text("Data Flow in Training", font_size=42)
        title.to_edge(UP)
        self.add(title)

        # Create the flow diagram
        self.create_flow_diagram()

    def create_flow_diagram(self):
        # Components
        components = [
            ("Dataset\n(FineWeb-EDU)", NANOCHAT_BLUE),
            ("Tokenizer\n(BPE)", NANOCHAT_GREEN),
            ("DataLoader\n(Batching)", NANOCHAT_YELLOW),
            ("Model\n(Forward)", NANOCHAT_PURPLE),
            ("Loss\n(CrossEntropy)", NANOCHAT_RED),
        ]

        boxes = VGroup()
        for name, color in components:
            box = Rectangle(
                width=2, height=1.2,
                fill_color=color,
                fill_opacity=0.3,
                stroke_color=color,
            )
            label = Text(name, font_size=16)
            label.move_to(box)
            boxes.add(VGroup(box, label))

        boxes.arrange(RIGHT, buff=0.5)
        boxes.center()

        # Arrows
        arrows = VGroup()
        for i in range(len(boxes) - 1):
            arrow = Arrow(
                boxes[i].get_right(),
                boxes[i + 1].get_left(),
                buff=0.1,
                stroke_width=2,
            )
            arrows.add(arrow)

        # Data examples flowing through
        self.play(
            LaggedStartMap(FadeIn, boxes, lag_ratio=0.2),
            run_time=2,
        )
        self.play(
            LaggedStartMap(GrowArrow, arrows, lag_ratio=0.2),
        )
        self.wait()

        # Show sample data transformations
        samples = [
            "Raw text: 'The quick brown fox...'",
            "Tokens: [464, 2068, 7586, ...]",
            "Batch: shape (32, 2048)",
            "Logits: shape (32, 2048, 65536)",
            "Loss: 2.34",
        ]

        for box, sample in zip(boxes, samples):
            sample_text = Text(sample, font_size=14, color=GREY_B)
            sample_text.next_to(box, DOWN, buff=0.2)
            self.play(Write(sample_text), run_time=0.5)

        self.wait(2)


# =============================================================================
# Run with: manimgl training_details.py <SceneName>
# Examples:
#   manimgl training_details.py WeightMatrixUpdateScene
#   manimgl training_details.py GradientFlowScene
#   manimgl training_details.py LiveTrainingSimScene
#   manimgl training_details.py CheckpointScene
#   manimgl training_details.py BatchSizeTradeoffScene
#   manimgl training_details.py DataFlowScene
# =============================================================================

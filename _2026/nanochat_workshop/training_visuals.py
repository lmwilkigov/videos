"""
Nanochat Training Workshop Visualisations
Module 3: Training Pipeline End-to-End

These scenes visualise key concepts from nanochat's training pipeline:
- Loss curves and optimisation
- Learning rate schedules (warmup/warmdown)
- Gradient accumulation and batch processing
- Dual optimiser setup (Muon + AdamW)
- The training loop

Run individual scenes with:
    manimgl training_visuals.py <SceneName>
"""

import sys
from pathlib import Path
# Add the videos directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from manim_imports_ext import *
from _2024.transformers.helpers import (
    Dial, MachineWithDials, WeightMatrix, NumericEmbedding,
    value_to_color, softmax, NeuralNetwork
)


# =============================================================================
# CONSTANTS - Nanochat specific values
# =============================================================================

NANOCHAT_BLUE = "#3B82F6"
NANOCHAT_RED = "#EF4444"
NANOCHAT_GREEN = "#10B981"
NANOCHAT_YELLOW = "#F59E0B"
NANOCHAT_PURPLE = "#8B5CF6"

# Nanochat d20 model hyperparameters
D20_CONFIG = {
    "depth": 20,
    "model_dim": 1280,
    "num_heads": 10,
    "total_batch_size": 524288,
    "warmdown_ratio": 0.4,
}


# =============================================================================
# SCENE 1: Loss Curve Visualisation
# =============================================================================

class LossCurveScene(InteractiveScene):
    """
    Visualises a typical training loss curve with key features:
    - Initial high loss
    - Rapid descent
    - Gradual convergence
    - Noise/variance in the curve
    """

    def construct(self):
        # Set up axes
        axes = self.get_loss_axes()
        self.add(axes)

        # Title
        title = Text("Training Loss Over Time", font_size=48)
        title.to_edge(UP)
        self.add(title)

        # Animate the loss curve
        self.animate_loss_curve(axes)

        # Add annotations
        self.add_loss_annotations(axes)

    def get_loss_axes(self):
        axes = Axes(
            x_range=[0, 21400, 2000],
            y_range=[0, 4, 0.5],
            width=10,
            height=5,
        )
        axes.to_edge(DOWN, buff=1)

        # Labels
        x_label = Text("Training Steps", font_size=24)
        x_label.next_to(axes.x_axis, DOWN)
        y_label = Text("Loss (BPB)", font_size=24)
        y_label.next_to(axes.y_axis, LEFT).rotate(90 * DEGREES)

        axes.add(x_label, y_label)
        return axes

    def loss_function(self, x):
        """Simulates a realistic loss curve with noise"""
        # Base exponential decay
        base = 3.5 * np.exp(-x / 5000) + 0.8
        # Add some noise
        noise = 0.05 * np.sin(x / 200) * np.exp(-x / 10000)
        return max(base + noise, 0.75)

    def animate_loss_curve(self, axes):
        # Create the loss curve
        curve = axes.get_graph(
            self.loss_function,
            x_range=[0, 21400],
            color=NANOCHAT_BLUE,
            stroke_width=3,
        )

        # Animate drawing the curve
        dot = Dot(color=NANOCHAT_YELLOW)
        dot.move_to(axes.c2p(0, self.loss_function(0)))

        # Loss display
        loss_display = VGroup(
            Text("Loss: ", font_size=36),
            DecimalNumber(self.loss_function(0), num_decimal_places=4, font_size=36)
        ).arrange(RIGHT)
        loss_display.to_corner(UR)

        self.add(dot, loss_display)

        def update_dot(mob, alpha):
            x = alpha * 21400
            y = self.loss_function(x)
            mob.move_to(axes.c2p(x, y))
            loss_display[1].set_value(y)

        self.play(
            ShowCreation(curve),
            UpdateFromAlphaFunc(dot, update_dot),
            run_time=6,
            rate_func=linear,
        )
        self.wait()

        self.curve = curve
        self.dot = dot
        self.loss_display = loss_display

    def add_loss_annotations(self, axes):
        # Highlight key regions with simple rectangles

        # Fast learning phase
        fast_label = Text("Rapid\nDescent", font_size=24, color=NANOCHAT_GREEN)
        fast_label.move_to(axes.c2p(2500, 2.5))

        fast_brace = Brace(
            Line(axes.c2p(0, 0), axes.c2p(5000, 0)),
            DOWN,
            color=NANOCHAT_GREEN,
        )

        # Convergence phase
        converge_label = Text("Convergence", font_size=24, color=NANOCHAT_PURPLE)
        converge_label.move_to(axes.c2p(18000, 1.5))

        converge_brace = Brace(
            Line(axes.c2p(15000, 0), axes.c2p(21400, 0)),
            DOWN,
            color=NANOCHAT_PURPLE,
        )

        self.play(
            GrowFromCenter(fast_brace),
            Write(fast_label),
        )
        self.wait()

        self.play(
            GrowFromCenter(converge_brace),
            Write(converge_label),
        )
        self.wait(2)


# =============================================================================
# SCENE 2: Learning Rate Schedule
# =============================================================================

class LearningRateScheduleScene(InteractiveScene):
    """
    Visualises nanochat's learning rate schedule:
    - Optional warmup (default 0%)
    - Constant plateau (60% of training)
    - Linear warmdown to final_lr_frac (last 40%)
    """

    def construct(self):
        # Title
        title = Text("Learning Rate Schedule", font_size=48)
        title.to_edge(UP)
        self.add(title)

        # Set up axes
        axes = self.get_schedule_axes()
        self.add(axes)

        # Show the schedule
        self.show_lr_schedule(axes)

        # Annotate regions
        self.annotate_schedule(axes)

        # Show effect on training
        self.show_dial_animation()

    def get_schedule_axes(self):
        axes = Axes(
            x_range=[0, 1, 0.2],
            y_range=[0, 1.1, 0.2],
            width=10,
            height=4,
        )
        axes.center().shift(0.5 * UP)

        # Labels
        x_label = Text("Training Progress", font_size=24)
        x_label.next_to(axes.x_axis, DOWN)
        y_label = Text("LR Multiplier", font_size=24)
        y_label.next_to(axes.y_axis, LEFT).rotate(90 * DEGREES)

        axes.add(x_label, y_label)
        return axes

    def lr_multiplier(self, progress, warmup_ratio=0.0, warmdown_ratio=0.4, final_lr_frac=0.0):
        """Nanochat's LR schedule from base_train.py"""
        if progress < warmup_ratio:
            return (progress + 0.001) / warmup_ratio
        elif progress <= 1.0 - warmdown_ratio:
            return 1.0
        else:
            warmdown_progress = (1.0 - progress) / warmdown_ratio
            return warmdown_progress * 1.0 + (1 - warmdown_progress) * final_lr_frac

    def show_lr_schedule(self, axes):
        # Default schedule (no warmup, 40% warmdown)
        default_curve = axes.get_graph(
            lambda x: self.lr_multiplier(x, 0, 0.4, 0),
            x_range=[0, 1],
            color=NANOCHAT_BLUE,
            stroke_width=4,
        )

        # Alternative with warmup
        warmup_curve = axes.get_graph(
            lambda x: self.lr_multiplier(x, 0.1, 0.4, 0),
            x_range=[0, 1],
            color=NANOCHAT_GREEN,
            stroke_width=3,
            stroke_opacity=0.5,
        )

        default_label = Text("Default (no warmup)", font_size=20, color=NANOCHAT_BLUE)
        default_label.next_to(axes.c2p(0.3, 1.0), UP)

        warmup_label = Text("With 10% warmup", font_size=20, color=NANOCHAT_GREEN)
        warmup_label.next_to(axes.c2p(0.05, 0.5), RIGHT)

        self.play(ShowCreation(default_curve), run_time=2)
        self.play(Write(default_label))
        self.wait()

        self.play(ShowCreation(warmup_curve), run_time=2)
        self.play(Write(warmup_label))
        self.wait()

        self.default_curve = default_curve

    def annotate_schedule(self, axes):
        # Constant phase annotation
        constant_brace = Brace(
            Line(axes.c2p(0, 1), axes.c2p(0.6, 1)),
            UP,
        )
        constant_text = constant_brace.get_text("Constant LR (60%)", font_size=20)

        # Warmdown phase annotation
        warmdown_brace = Brace(
            Line(axes.c2p(0.6, 0.5), axes.c2p(1.0, 0.5)),
            DOWN,
        )
        warmdown_text = warmdown_brace.get_text("Linear Decay (40%)", font_size=20)
        warmdown_text.set_color(NANOCHAT_RED)

        self.play(
            GrowFromCenter(constant_brace),
            Write(constant_text),
        )
        self.wait()

        self.play(
            GrowFromCenter(warmdown_brace),
            Write(warmdown_text),
        )
        self.wait(2)

    def show_dial_animation(self):
        # Show a dial that represents the learning rate
        dial = Dial(
            radius=0.8,
            value_range=(0, 1, 0.1),
            initial_value=1.0,
            needle_color=NANOCHAT_BLUE,
        )
        dial.to_edge(RIGHT).shift(DOWN)

        dial_label = Text("Learning Rate", font_size=24)
        dial_label.next_to(dial, UP)

        self.play(FadeIn(dial), Write(dial_label))

        # Animate the dial following the schedule
        for progress in [0.3, 0.6, 0.7, 0.8, 0.9, 1.0]:
            lr = self.lr_multiplier(progress, 0, 0.4, 0)
            self.play(dial.animate_set_value(lr), run_time=0.5)

        self.wait()


# =============================================================================
# SCENE 3: Gradient Accumulation
# =============================================================================

class GradientAccumulationScene(InteractiveScene):
    """
    Visualises how gradient accumulation works:
    - Multiple micro-batches
    - Gradients sum up
    - Single optimiser step

    From nanochat:
    tokens_per_fwdbwd = device_batch_size * max_seq_len
    grad_accum_steps = total_batch_size // (tokens_per_fwdbwd * world_size)
    """

    def construct(self):
        # Title
        title = Text("Gradient Accumulation", font_size=48)
        title.to_edge(UP)
        self.add(title)

        # Show the concept
        self.show_batch_breakdown()
        self.show_accumulation_process()
        self.show_final_update()

    def show_batch_breakdown(self):
        # Total batch visualisation
        total_batch = Rectangle(
            width=10, height=1.5,
            fill_color=NANOCHAT_BLUE,
            fill_opacity=0.3,
            stroke_color=NANOCHAT_BLUE,
        )
        total_batch.shift(2 * UP)

        total_label = Text("Total Batch: 524,288 tokens", font_size=24)
        total_label.next_to(total_batch, UP)

        self.play(
            DrawBorderThenFill(total_batch),
            Write(total_label),
        )
        self.wait()

        # Split into micro-batches
        n_microbatches = 8
        micro_width = total_batch.get_width() / n_microbatches
        micro_batches = VGroup(*[
            Rectangle(
                width=micro_width - 0.1,
                height=1.3,
                fill_color=NANOCHAT_GREEN,
                fill_opacity=0.5,
                stroke_color=NANOCHAT_GREEN,
            )
            for _ in range(n_microbatches)
        ])
        micro_batches.arrange(RIGHT, buff=0.1)
        micro_batches.move_to(total_batch)

        micro_labels = VGroup(*[
            Text(f"μB{i+1}", font_size=16)
            for i in range(n_microbatches)
        ])
        for label, batch in zip(micro_labels, micro_batches):
            label.move_to(batch)

        self.play(
            FadeOut(total_batch),
            LaggedStartMap(FadeIn, micro_batches, lag_ratio=0.1),
            LaggedStartMap(Write, micro_labels, lag_ratio=0.1),
            run_time=2,
        )
        self.wait()

        self.micro_batches = micro_batches
        self.micro_labels = micro_labels

    def show_accumulation_process(self):
        micro_batches = self.micro_batches

        # Gradient vectors
        gradient_vectors = VGroup()
        accumulated = VGroup()

        # Show each micro-batch producing a gradient
        for i, batch in enumerate(micro_batches):
            # Create gradient arrow
            grad_arrow = Arrow(
                batch.get_bottom(),
                batch.get_bottom() + 1.5 * DOWN,
                color=NANOCHAT_YELLOW,
                stroke_width=3,
            )
            grad_label = Tex(R"\nabla L_" + str(i+1), font_size=24)
            grad_label.next_to(grad_arrow, RIGHT, buff=0.1)

            gradient_vectors.add(VGroup(grad_arrow, grad_label))

            if i == 0:
                self.play(
                    GrowArrow(grad_arrow),
                    Write(grad_label),
                )
            else:
                self.play(
                    GrowArrow(grad_arrow),
                    Write(grad_label),
                    run_time=0.3,
                )

        self.wait()

        # Show accumulation with plus signs
        sum_point = 2.5 * DOWN
        sum_symbol = Tex(R"\sum_{i=1}^{8} \nabla L_i", font_size=36)
        sum_symbol.move_to(sum_point)

        # Animate gradients flowing to sum
        self.play(
            *[
                grad.animate.move_to(sum_point).scale(0.3).set_opacity(0.5)
                for grad in gradient_vectors
            ],
            run_time=1.5,
        )
        self.play(
            FadeOut(gradient_vectors),
            Write(sum_symbol),
        )
        self.wait()

        self.sum_symbol = sum_symbol

    def show_final_update(self):
        sum_symbol = self.sum_symbol

        # Show the update step
        update_box = Rectangle(
            width=4, height=1,
            fill_color=NANOCHAT_PURPLE,
            fill_opacity=0.3,
            stroke_color=NANOCHAT_PURPLE,
        )
        update_box.next_to(sum_symbol, DOWN, buff=0.5)

        update_text = Text("optimizer.step()", font_size=24, font="Menlo")
        update_text.move_to(update_box)

        arrow = Arrow(sum_symbol.get_bottom(), update_box.get_top(), color=WHITE)

        self.play(
            GrowArrow(arrow),
            DrawBorderThenFill(update_box),
            Write(update_text),
        )
        self.wait()

        # Highlight the key insight
        insight = Text(
            "One optimiser step per accumulated batch",
            font_size=28,
            color=NANOCHAT_YELLOW,
        )
        insight.to_edge(DOWN)

        self.play(Write(insight))
        self.wait(2)


# =============================================================================
# SCENE 4: Dual Optimiser Setup (Muon + AdamW)
# =============================================================================

class DualOptimiserScene(InteractiveScene):
    """
    Visualises nanochat's dual optimiser strategy:
    - Muon for matrix (attention/MLP) parameters
    - AdamW for embedding and unembedding parameters

    Key insight: Different parameter types benefit from different optimisers
    """

    def construct(self):
        # Title
        title = Text("Dual Optimiser Strategy", font_size=48)
        title.to_edge(UP)
        self.add(title)

        # Show the model architecture split
        self.show_model_split()

        # Show the two optimisers
        self.show_optimiser_assignment()

        # Animate the update process
        self.animate_updates()

    def show_model_split(self):
        # Create a simplified model diagram
        embedding = Rectangle(
            width=2, height=1,
            fill_color=NANOCHAT_BLUE,
            fill_opacity=0.5,
        )
        embedding_label = Text("Embedding\n(wte)", font_size=18)
        embedding_label.move_to(embedding)
        embedding_group = VGroup(embedding, embedding_label)

        # Transformer blocks
        blocks = VGroup(*[
            Rectangle(
                width=3, height=0.6,
                fill_color=NANOCHAT_GREEN,
                fill_opacity=0.5,
            )
            for _ in range(4)
        ])
        blocks.arrange(DOWN, buff=0.1)
        block_label = Text("Transformer\nBlocks (×20)", font_size=18)
        block_label.move_to(blocks)
        blocks_group = VGroup(blocks, block_label)

        # LM head
        lm_head = Rectangle(
            width=2, height=1,
            fill_color=NANOCHAT_BLUE,
            fill_opacity=0.5,
        )
        lm_head_label = Text("LM Head\n(lm_head)", font_size=18)
        lm_head_label.move_to(lm_head)
        lm_head_group = VGroup(lm_head, lm_head_label)

        # Arrange
        model_parts = VGroup(embedding_group, blocks_group, lm_head_group)
        model_parts.arrange(DOWN, buff=0.3)
        model_parts.center().shift(0.5 * UP)

        # Add arrows
        arrows = VGroup(
            Arrow(embedding.get_bottom(), blocks.get_top(), buff=0.1),
            Arrow(blocks.get_bottom(), lm_head.get_top(), buff=0.1),
        )

        self.play(
            LaggedStartMap(FadeIn, model_parts, lag_ratio=0.3),
            LaggedStartMap(GrowArrow, arrows, lag_ratio=0.3),
            run_time=2,
        )
        self.wait()

        self.embedding_group = embedding_group
        self.blocks_group = blocks_group
        self.lm_head_group = lm_head_group

    def show_optimiser_assignment(self):
        # AdamW box
        adamw_box = Rectangle(
            width=3, height=1.5,
            fill_color=NANOCHAT_YELLOW,
            fill_opacity=0.2,
            stroke_color=NANOCHAT_YELLOW,
        )
        adamw_box.to_edge(LEFT, buff=1)
        adamw_label = Text("AdamW", font_size=28, color=NANOCHAT_YELLOW)
        adamw_label.next_to(adamw_box, UP)
        adamw_params = Text("lr=0.2 (embed)\nlr=0.004 (unembed)", font_size=16)
        adamw_params.move_to(adamw_box)
        adamw_group = VGroup(adamw_box, adamw_label, adamw_params)

        # Muon box
        muon_box = Rectangle(
            width=3, height=1.5,
            fill_color=NANOCHAT_PURPLE,
            fill_opacity=0.2,
            stroke_color=NANOCHAT_PURPLE,
        )
        muon_box.to_edge(RIGHT, buff=1)
        muon_label = Text("Muon", font_size=28, color=NANOCHAT_PURPLE)
        muon_label.next_to(muon_box, UP)
        muon_params = Text("lr=0.02\nmomentum=0.95", font_size=16)
        muon_params.move_to(muon_box)
        muon_group = VGroup(muon_box, muon_label, muon_params)

        self.play(
            FadeIn(adamw_group),
            FadeIn(muon_group),
        )
        self.wait()

        # Draw assignment arrows
        embed_arrow = Arrow(
            self.embedding_group.get_left(),
            adamw_box.get_right(),
            color=NANOCHAT_YELLOW,
        )
        lm_head_arrow = Arrow(
            self.lm_head_group.get_left(),
            adamw_box.get_right(),
            color=NANOCHAT_YELLOW,
        )
        blocks_arrow = Arrow(
            self.blocks_group.get_right(),
            muon_box.get_left(),
            color=NANOCHAT_PURPLE,
        )

        self.play(
            GrowArrow(embed_arrow),
            GrowArrow(lm_head_arrow),
        )
        self.play(GrowArrow(blocks_arrow))
        self.wait()

        self.adamw_group = adamw_group
        self.muon_group = muon_group

    def animate_updates(self):
        # Show the key insight about Muon
        muon_insight = VGroup(
            Text("Muon: Newton-Schulz Orthogonalisation", font_size=24),
            Tex(R"G \rightarrow \text{orthogonal}(G)", font_size=28),
        ).arrange(DOWN)
        muon_insight.to_edge(DOWN)

        self.play(Write(muon_insight))
        self.wait(2)


# =============================================================================
# SCENE 5: Training Loop Visualisation
# =============================================================================

class TrainingLoopScene(InteractiveScene):
    """
    Visualises the complete training loop:
    1. Load batch
    2. Forward pass
    3. Compute loss
    4. Backward pass
    5. Accumulate gradients
    6. Update parameters
    7. Repeat
    """

    def construct(self):
        # Title
        title = Text("The Training Loop", font_size=48)
        title.to_edge(UP)
        self.add(title)

        # Create the loop diagram
        self.create_loop_diagram()

        # Animate through the loop
        self.animate_loop()

    def create_loop_diagram(self):
        # Create boxes for each step
        steps = [
            ("1. Load Batch", NANOCHAT_BLUE),
            ("2. Forward Pass", NANOCHAT_GREEN),
            ("3. Compute Loss", NANOCHAT_RED),
            ("4. Backward Pass", NANOCHAT_YELLOW),
            ("5. Accumulate", NANOCHAT_PURPLE),
            ("6. Update Params", WHITE),
        ]

        boxes = VGroup()
        for text, color in steps:
            box = Rectangle(
                width=2.5, height=0.8,
                fill_color=color,
                fill_opacity=0.3,
                stroke_color=color,
            )
            label = Text(text, font_size=18)
            label.move_to(box)
            boxes.add(VGroup(box, label))

        # Arrange in a circle
        boxes.arrange_in_grid(rows=2, cols=3, buff=0.5)
        boxes.center()

        # Add arrows connecting the boxes
        arrows = VGroup()
        for i in range(len(boxes) - 1):
            start = boxes[i].get_right() if i < 2 else boxes[i].get_left()
            end = boxes[i + 1].get_left() if i < 2 else boxes[i + 1].get_right()
            if i == 2:  # Wrap to next row
                start = boxes[i].get_bottom()
                end = boxes[i + 1].get_top()
            arrow = Arrow(start, end, buff=0.1, stroke_width=2)
            arrows.add(arrow)

        # Closing arrow (loop back)
        loop_arrow = CurvedArrow(
            boxes[-1].get_bottom() + 0.3 * DOWN,
            boxes[0].get_bottom() + 0.3 * DOWN,
            angle=-TAU/3,
            color=NANOCHAT_GREEN,
        )
        arrows.add(loop_arrow)

        self.play(
            LaggedStartMap(FadeIn, boxes, lag_ratio=0.2),
            run_time=2,
        )
        self.play(
            LaggedStartMap(GrowArrow, arrows, lag_ratio=0.2),
            run_time=2,
        )
        self.wait()

        self.boxes = boxes
        self.arrows = arrows

    def animate_loop(self):
        boxes = self.boxes

        # Highlight each step in sequence
        for iteration in range(2):
            for i, box in enumerate(boxes):
                highlight = SurroundingRectangle(
                    box,
                    color=YELLOW,
                    stroke_width=4,
                    buff=0.1,
                )

                if iteration == 0:
                    self.play(ShowCreation(highlight), run_time=0.5)
                    self.wait(0.3)
                    self.play(FadeOut(highlight), run_time=0.3)
                else:
                    self.play(
                        ShowCreation(highlight),
                        FadeOut(highlight),
                        run_time=0.3,
                    )

        # Show step counter
        step_counter = VGroup(
            Text("Step: ", font_size=36),
            Integer(0, font_size=36),
        ).arrange(RIGHT)
        step_counter.to_corner(DR)

        self.play(Write(step_counter))

        # Animate step counter
        for step in range(1, 11):
            self.play(
                step_counter[1].animate.set_value(step),
                run_time=0.2,
            )

        self.wait()


# =============================================================================
# SCENE 6: Bits-Per-Byte Loss Metric
# =============================================================================

class BitsPerByteScene(InteractiveScene):
    """
    Explains the BPB (bits-per-byte) loss metric:
    - Tokenizer-invariant measure
    - Accounts for different vocabulary sizes
    - Better for comparing models with different tokenizers
    """

    def construct(self):
        # Title
        title = Text("Bits-Per-Byte (BPB)", font_size=48)
        title.to_edge(UP)
        self.add(title)

        # Show the formula
        self.show_formula()

        # Explain why it matters
        self.explain_invariance()

    def show_formula(self):
        # BPB formula
        formula = Tex(
            R"\text{BPB} = \frac{\text{Cross-Entropy Loss}}{\text{Bytes per Token}}",
            font_size=36,
        )
        formula.center().shift(UP)

        self.play(Write(formula))
        self.wait()

        # Expanded form
        expanded = Tex(
            R"\text{BPB} = \frac{-\sum \log p(t_i | t_{<i})}{\sum \text{len}(t_i)}",
            font_size=32,
        )
        expanded.next_to(formula, DOWN, buff=0.5)

        self.play(Write(expanded))
        self.wait()

        self.formula = formula

    def explain_invariance(self):
        # Show comparison
        comparison = VGroup(
            Text("Standard Loss:", font_size=24),
            Text("Depends on vocabulary size", font_size=20, color=NANOCHAT_RED),
            Text("BPB:", font_size=24),
            Text("Comparable across tokenizers", font_size=20, color=NANOCHAT_GREEN),
        )
        comparison.arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        comparison.to_edge(DOWN, buff=1)

        self.play(
            Write(comparison[0]),
            Write(comparison[1]),
        )
        self.wait()

        self.play(
            Write(comparison[2]),
            Write(comparison[3]),
        )
        self.wait(2)


# =============================================================================
# SCENE 7: Four-Stage Pipeline Overview
# =============================================================================

class FourStagePipelineScene(InteractiveScene):
    """
    Overview of nanochat's four training stages:
    1. Pretraining (base_train.py)
    2. Midtraining (mid_train.py)
    3. SFT (chat_sft.py)
    4. RL (chat_rl.py)
    """

    def construct(self):
        # Title
        title = Text("Nanochat Training Pipeline", font_size=48)
        title.to_edge(UP)
        self.add(title)

        # Create the pipeline
        self.create_pipeline()

        # Highlight each stage
        self.highlight_stages()

    def create_pipeline(self):
        stages = [
            ("1. Pretraining", "FineWeb-EDU\n11.2B tokens", NANOCHAT_BLUE),
            ("2. Midtraining", "SmolTalk + MMLU\n+ GSM8K", NANOCHAT_GREEN),
            ("3. SFT", "Conversations\n+ ARC", NANOCHAT_YELLOW),
            ("4. RL (GRPO)", "GSM8K\nMath RL", NANOCHAT_PURPLE),
        ]

        boxes = VGroup()
        for name, desc, color in stages:
            box = Rectangle(
                width=2.8, height=2,
                fill_color=color,
                fill_opacity=0.3,
                stroke_color=color,
                stroke_width=2,
            )
            name_text = Text(name, font_size=22)
            name_text.next_to(box.get_top(), DOWN, buff=0.2)
            desc_text = Text(desc, font_size=16)
            desc_text.next_to(name_text, DOWN, buff=0.2)

            stage_group = VGroup(box, name_text, desc_text)
            boxes.add(stage_group)

        boxes.arrange(RIGHT, buff=0.3)
        boxes.center()

        # Arrows between stages
        arrows = VGroup()
        for i in range(len(boxes) - 1):
            arrow = Arrow(
                boxes[i].get_right(),
                boxes[i + 1].get_left(),
                buff=0.1,
                stroke_width=3,
            )
            arrows.add(arrow)

        self.play(
            LaggedStartMap(FadeIn, boxes, lag_ratio=0.3),
            run_time=2,
        )
        self.play(
            LaggedStartMap(GrowArrow, arrows, lag_ratio=0.3),
        )
        self.wait()

        self.boxes = boxes
        self.arrows = arrows

    def highlight_stages(self):
        boxes = self.boxes

        # Stage descriptions
        descriptions = [
            "Learn language patterns from raw text",
            "Adapt to conversations and multiple-choice",
            "High-quality instruction following",
            "Improve specific capabilities (math)",
        ]

        for i, (box, desc) in enumerate(zip(boxes, descriptions)):
            highlight = SurroundingRectangle(box, color=WHITE, stroke_width=3)
            desc_text = Text(desc, font_size=24)
            desc_text.to_edge(DOWN, buff=0.5)

            self.play(
                ShowCreation(highlight),
                Write(desc_text),
            )
            self.wait(1.5)
            self.play(
                FadeOut(highlight),
                FadeOut(desc_text),
            )

        self.wait()


# =============================================================================
# SCENE 8: Muon Optimiser Visualisation
# =============================================================================

class MuonOptimiserScene(InteractiveScene):
    """
    Visualises the Muon optimiser:
    - SGD with momentum
    - Newton-Schulz orthogonalisation
    - The key insight: gradients become orthogonal
    """

    def construct(self):
        # Title
        title = Text("Muon Optimiser", font_size=48)
        subtitle = Text("MomentUm Orthogonalised by Newton-schulz", font_size=24, color=GREY_B)
        title.to_edge(UP)
        subtitle.next_to(title, DOWN)
        self.add(title, subtitle)

        # Show the algorithm steps
        self.show_algorithm()

        # Visualise orthogonalisation
        self.visualise_orthogonalisation()

    def show_algorithm(self):
        steps = VGroup(
            Text("1. Compute gradient g", font_size=24),
            Text("2. Update momentum buffer: buf ← lerp(buf, g, 1-β)", font_size=24),
            Text("3. Apply Nesterov: g ← lerp(g, buf, β)", font_size=24),
            Text("4. Orthogonalise: g ← Newton-Schulz(g)", font_size=24, color=NANOCHAT_YELLOW),
            Text("5. Update: θ ← θ - lr × g", font_size=24),
        )
        steps.arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        steps.center().shift(0.5 * UP)

        for step in steps:
            self.play(Write(step), run_time=0.8)
            self.wait(0.5)

        self.wait()
        self.play(FadeOut(steps))

    def visualise_orthogonalisation(self):
        # Show a 2D visualisation of orthogonalisation
        plane = NumberPlane(
            x_range=[-3, 3],
            y_range=[-3, 3],
        )
        plane.set_width(6)
        plane.set_height(6)
        plane.center()

        self.play(ShowCreation(plane), run_time=1)

        # Original gradient vector (non-orthogonal)
        original = Arrow(
            ORIGIN, 2 * RIGHT + 1.5 * UP,
            color=NANOCHAT_RED,
            stroke_width=4,
        )
        original.move_to(plane.get_center(), aligned_edge=ORIGIN)
        original_label = Text("Original g", font_size=20, color=NANOCHAT_RED)
        original_label.next_to(original.get_end(), UR, buff=0.1)

        # Orthogonalised gradient
        ortho = Arrow(
            ORIGIN, 2.5 * (RIGHT + UP) / np.sqrt(2),
            color=NANOCHAT_GREEN,
            stroke_width=4,
        )
        ortho.move_to(plane.get_center(), aligned_edge=ORIGIN)
        ortho_label = Text("Orthogonalised", font_size=20, color=NANOCHAT_GREEN)
        ortho_label.next_to(ortho.get_end(), UR, buff=0.1)

        self.play(
            GrowArrow(original),
            Write(original_label),
        )
        self.wait()

        self.play(
            Transform(original.copy(), ortho),
            Write(ortho_label),
        )
        self.wait()

        # Show the Newton-Schulz iteration
        ns_formula = Tex(
            R"X_{k+1} = aX_k + bX_kX_k^T X_k + c(X_kX_k^T)^2 X_k",
            font_size=28,
        )
        ns_formula.to_edge(DOWN)

        self.play(Write(ns_formula))
        self.wait(2)


# =============================================================================
# UTILITY SCENE: Workshop Summary
# =============================================================================

class WorkshopSummaryScene(InteractiveScene):
    """
    Summary slide for Module 3
    """

    def construct(self):
        title = Text("Module 3: Key Takeaways", font_size=48)
        title.to_edge(UP)
        self.add(title)

        takeaways = VGroup(
            Text("1. Four-stage pipeline: Pretrain → Midtrain → SFT → RL", font_size=24),
            Text("2. Dual optimisers: Muon (matrices) + AdamW (embeddings)", font_size=24),
            Text("3. Gradient accumulation enables large effective batches", font_size=24),
            Text("4. LR schedule: 60% constant, 40% linear decay", font_size=24),
            Text("5. BPB metric: tokenizer-invariant loss measurement", font_size=24),
        )
        takeaways.arrange(DOWN, aligned_edge=LEFT, buff=0.4)
        takeaways.center()

        for item in takeaways:
            self.play(Write(item), run_time=1)
            self.wait(0.5)

        self.wait(2)


# =============================================================================
# Run with: manimgl training_visuals.py <SceneName>
# Examples:
#   manimgl training_visuals.py LossCurveScene
#   manimgl training_visuals.py LearningRateScheduleScene
#   manimgl training_visuals.py GradientAccumulationScene
#   manimgl training_visuals.py DualOptimiserScene
#   manimgl training_visuals.py TrainingLoopScene
#   manimgl training_visuals.py FourStagePipelineScene
#   manimgl training_visuals.py MuonOptimiserScene
# =============================================================================

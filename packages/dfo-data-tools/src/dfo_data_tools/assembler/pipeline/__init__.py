"""Assembler operations for revises, frame descriptions and component readback.

A revise keeps the frame and its stored rendering, since `frame_ref` is create-only. No write pins
its frame; a share pins the frames of its cards. A render appends no revision.
"""

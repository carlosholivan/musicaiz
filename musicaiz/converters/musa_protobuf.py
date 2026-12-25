from musicaiz._optional import LazyModule

musicaiz_pb2 = LazyModule("musicaiz.converters.protobuf.musicaiz_pb2", "protobuf")


def musa_to_proto(musa_obj):
    """
    Converts the Musa class attributes to a protobuf.
    The protobuf follows the nomenclature and naming in musicaiz and the
    same logic as the Musa class. As an example, is we set Musa's arg
    `structure="bars"` the notes will be grouped inside the bars that'll be
    inside the instruments.

    Returns
    -------

    proto:
        The output protobuf.
    """
    proto = musicaiz_pb2.Musa()

    # Time signature data
    proto_time_signature_changes = proto.time_signature_changes.add()
    proto_time_signature_changes = musa_obj.time_signature_changes

    proto_subdivision_note = proto.subdivision_note.add()
    proto_subdivision_note = proto.subdivision_note.add()

    proto_file = proto.file.add()
    proto_file = musa_obj.file

    proto_total_bars = proto.total_bars.add()
    proto_total_bars = musa_obj.total_bars

    proto_tonality = proto.tonality.add()
    proto_tonality = musa_obj.tonality

    proto_resolution = proto.resolution.add()
    proto_resolution = musa_obj.resolution

    proto_is_quantized = proto.is_quantized.add()
    proto_is_quantized = musa_obj.is_quantized

    proto_quantizer_args = proto.quantizer_args.add()
    proto_quantizer_args = musa_obj.quantizer_args

    proto_absolute_timing = proto.absolute_timing.add()
    proto_absolute_timing = musa_obj.absolute_timing

    proto_cut_notes = proto.cut_notes.add()
    proto_cut_notes = musa_obj.cut_notes

    proto_tempo_changes = proto.tempo_changes.add()
    proto_tempo_changes = musa_obj.tempo_changes

    proto_instruments_progs = proto.instruments_progs.add()
    proto_instruments_progs = musa_obj.instruments_progs

    # Other parameters (quantization, PPQ...)
    for instr in musa_obj.instruments:
        proto_instruments = proto.instruments.add()
        proto_instruments.program = instr.program
        proto_instruments.name = instr.name
        proto_instruments.family = instr.family if instr.family is not None else ""
        proto_instruments.is_drum = instr.is_drum

    # loop in bars to add them to the protobuf
    for bar in musa_obj.bars:
        proto_bars = proto.bars.add()
        proto_bars.bpm = bar.bpm
        proto_bars.time_sig = bar.time_sig.time_sig
        proto_bars.resolution = bar.resolution
        proto_bars.absolute_timing = bar.absolute_timing
        proto_bars.note_density = bar.note_density
        proto_bars.harmonic_density = bar.harmonic_density
        proto_bars.start_ticks = bar.start_ticks
        proto_bars.end_ticks = bar.end_ticks
        proto_bars.start_sec = bar.start_sec
        proto_bars.end_sec = bar.end_sec

    # loop in notes to add them to the protobuf
    for note in musa_obj.notes:
        proto_note = proto.notes.add()
        proto_note.pitch = note.pitch
        proto_note.pitch_name = note.pitch_name
        proto_note.note_name = note.note_name
        proto_note.octave = note.octave
        proto_note.ligated = note.ligated
        proto_note.start_ticks = note.start_ticks
        proto_note.end_ticks = note.end_ticks
        proto_note.start_sec = note.start_sec
        proto_note.end_sec = note.end_sec
        proto_note.symbolic = note.symbolic
        proto_note.velocity = note.velocity
        proto_note.instrument_prog = note.instrument_prog
        proto_note.instrument_idx = note.instrument_idx
        proto_note.beat_idx = note.beat_idx
        proto_note.bar_idx = note.bar_idx
        proto_note.subbeat_idx = note.subbeat_idx

    for beat in musa_obj.beats:
        proto_beat = proto.beats.add()
        proto_beat.time_sig = beat.time_sig.time_sig
        proto_beat.bpm = beat.bpm
        proto_beat.global_idx = beat.global_idx
        proto_beat.bar_idx = beat.bar_idx
        proto_beat.start_sec = beat.start_sec
        proto_beat.end_sec = beat.end_sec
        proto_beat.start_ticks = beat.start_ticks
        proto_beat.end_ticks = beat.end_ticks

    for subbeat in musa_obj.subbeats:
        proto_subbeat = proto.subbeats.add()
        proto_subbeat.global_idx = subbeat.global_idx
        proto_subbeat.bar_idx = subbeat.bar_idx
        proto_subbeat.beat_idx = subbeat.beat_idx
        proto_subbeat.start_sec = subbeat.start_sec
        proto_subbeat.end_sec = subbeat.end_sec
        proto_subbeat.start_ticks = subbeat.start_ticks
        proto_subbeat.end_ticks = subbeat.end_ticks

    return proto


def proto_to_musa(protobuf):
    """
    Converts a protobuf to a Musa object.

    The tempo changes are restored with the precision of a beat, which is what
    the protobuf stores.

    Returns
    -------

    midi: Musa
        The output Musa object.
    """
    from musicaiz.io import NoteEvent, ScoreData, TrackData
    from musicaiz.loaders import Musa

    score = ScoreData(protobuf.bars[0].resolution if protobuf.bars else 96)
    for instr in protobuf.instruments:
        score.tracks.append(TrackData(name=instr.name, program=instr.program, is_drum=instr.is_drum))
    for note in protobuf.notes:
        score.tracks[note.instrument_idx].notes.append(
            NoteEvent(note.start_ticks, note.end_ticks, note.pitch, note.velocity)
        )
    for beat in protobuf.beats:
        if not score.tempos or score.tempos[-1][1] != beat.bpm:
            score.tempos.append((beat.start_ticks, beat.bpm))
    for bar in protobuf.bars:
        num, den = map(int, bar.time_sig.split("/"))
        if not score.time_signatures or score.time_signatures[-1][1:] != (num, den):
            score.time_signatures.append((bar.start_ticks, num, den))
    return Musa.from_score(score)

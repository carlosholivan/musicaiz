/* The slow loops of musicaiz in C: reading MIDI files, writing tokens and training tokenizers.
 *
 * It is optional. Everything here has a version in Python that gives the same result
 * (io/midi.py and tokenizers/), and the tests compare both.
 *
 * Only the stable part of the Python API is used, so one binary works in every version from 3.9 (see setup.py).
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DRUM_CHANNEL 9
#define KEYS (16 * 128)

/* The same fields as NOTE_DTYPE of io/score_data.py, without padding */
#define ROW 43
enum { START = 0, END = 8, START_SEC = 16, END_SEC = 24, PITCH = 32, VELOCITY = 34, TRACK = 36, PROGRAM = 40, IS_DRUM = 42 };

typedef struct {
    int64_t start, end;
    int32_t track;
    uint8_t pitch, velocity, program, is_drum;
} Note;

typedef struct {
    int64_t tick;
    double bpm, sec, sec_per_tick;
} Tempo;

typedef struct {
    int64_t tick;
    int a, b;
} Event;

typedef struct {
    int64_t name;  /* where the name of the track is in the file */
    int64_t name_len, count, controls, bends;
    int program, is_drum;
} Track;

/* A control change, or a pitch bend, whose number is -1 */
typedef struct {
    int64_t tick;
    int32_t track;
    int16_t number, value;
    uint8_t channel, program;
} Control;

/* A lyric, or a marker. The track is -1 if there are no notes with the lyrics. */
typedef struct {
    int64_t tick, place, len;
    int32_t track;
} Words;

/* The first note of a program, and how many controls were before it */
typedef struct {
    int32_t key;
    size_t controls;
} First;

typedef struct {
    int64_t tick;
    int32_t next;
    uint8_t velocity, program;
} Pending;

typedef struct {
    int resolution;
    Note *notes;
    size_t n_notes, cap_notes;
    Track *tracks;
    size_t n_tracks, cap_tracks;
    Tempo *tempos;
    size_t n_tempos, cap_tempos;
    Event *meters, *keys;
    size_t n_meters, cap_meters, n_keys, cap_keys;
    Pending *pending;
    size_t n_pending, cap_pending;
    int32_t free;
    int only_notes;
    Control *controls;
    size_t n_controls, cap_controls;
    First *firsts;
    size_t n_firsts, cap_firsts;
    Words *lyrics, *markers;
    size_t n_lyrics, cap_lyrics, n_markers, cap_markers;
} Score;

typedef enum { OK = 0, NO_MEMORY, NO_STATUS } Result;

/* ------------------------------------------------------------------ memory */
static int grow(void **data, size_t *capacity, size_t needed, size_t size)
{
    if (needed <= *capacity)
        return 1;
    size_t capacity_2 = *capacity ? *capacity * 2 : 64;
    while (capacity_2 < needed)
        capacity_2 *= 2;
    void *bigger = realloc(*data, capacity_2 * size);
    if (!bigger)
        return 0;
    *data = bigger;
    *capacity = capacity_2;
    return 1;
}

#define PUSH(s, field, n, cap) \
    (grow((void **)&(s)->field, &(s)->cap, (s)->n + 1, sizeof *(s)->field) ? &(s)->field[(s)->n++] : NULL)

static void free_score(Score *s)
{
    free(s->notes);
    free(s->tracks);
    free(s->tempos);
    free(s->meters);
    free(s->keys);
    free(s->pending);
    free(s->controls);
    free(s->firsts);
    free(s->lyrics);
    free(s->markers);
}

/* ------------------------------------------------------------------ sorting */
static inline int before(const Note *a, const Note *b, int with_pitch)
{
    if (a->start != b->start)
        return a->start < b->start;
    return with_pitch && a->pitch < b->pitch;
}

/* A stable merge sort. The notes of a file are almost in order, and then it is one pass. */
static void merge_sort(Note *notes, Note *spare, size_t n, int with_pitch)
{
    if (n <= 12) {
        for (size_t i = 1; i < n; i++) {
            Note note = notes[i];
            size_t j = i;
            for (; j && before(&note, &notes[j - 1], with_pitch); j--)
                notes[j] = notes[j - 1];
            notes[j] = note;
        }
        return;
    }
    size_t half = n / 2;
    merge_sort(notes, spare, half, with_pitch);
    merge_sort(notes + half, spare, n - half, with_pitch);
    if (!before(&notes[half], &notes[half - 1], with_pitch))
        return;
    memcpy(spare, notes, half * sizeof *notes);
    size_t i = 0, j = half, k = 0;
    while (i < half && j < n)
        notes[k++] = before(&notes[j], &spare[i], with_pitch) ? notes[j++] : spare[i++];
    memcpy(notes + k, spare + i, (half - i) * sizeof *notes);
}

/* The notes of each track together and sorted by their start */
static Result group_by_track(Score *s)
{
    if (!s->n_notes)
        return OK;
    Note *sorted = malloc(s->n_notes * sizeof *sorted);
    size_t *place = malloc((s->n_tracks + 1) * sizeof *place);
    if (!sorted || !place) {
        free(sorted);
        free(place);
        return NO_MEMORY;
    }
    place[0] = 0;
    for (size_t t = 0; t < s->n_tracks; t++)
        place[t + 1] = place[t] + (size_t)s->tracks[t].count;
    for (size_t i = 0; i < s->n_notes; i++)
        sorted[place[s->notes[i].track]++] = s->notes[i];
    size_t first = 0;
    for (size_t t = 0; t < s->n_tracks; t++) {
        merge_sort(sorted + first, s->notes, (size_t)s->tracks[t].count, 0);
        first += (size_t)s->tracks[t].count;
    }
    free(place);
    free(s->notes);
    s->notes = sorted;
    s->cap_notes = s->n_notes;
    return OK;
}

/* ------------------------------------------------------------------ reading MIDI */
/* Reads a number of variable length. Returns 0 if the file ends before it. */
static inline int read_varlen(const uint8_t *data, int64_t size, int64_t *i, int64_t *value)
{
    *value = 0;
    for (int n = 0; n < 4; n++) {
        if (*i >= size)
            return 0;
        uint8_t byte = data[(*i)++];
        *value = (*value << 7) | (byte & 0x7F);
        if (byte < 0x80)
            break;
    }
    return 1;
}

static int is_blank(const uint8_t *text, int64_t size)
{
    for (int64_t i = 0; i < size; i++)
        if (text[i] != 0 && text[i] != ' ')
            return 0;
    return 1;
}

static int add_words(Words *words, int64_t tick, int64_t place, int64_t len)
{
    if (!words)
        return 0;
    words->tick = tick;
    words->place = place;
    words->len = len;
    words->track = -1;
    return 1;
}

/* A control belongs to the track of its channel and its program. The ones before the first note go to the track that starts
 * after them, and without any they are lost, as in symusic. */
static void place_controls(Score *s, size_t first, const int32_t *track_of, const int32_t *has_started)
{
    int32_t next[16];
    size_t k = s->n_firsts;
    memset(next, -1, sizeof next);
    for (size_t i = s->n_controls; i-- > first;) {
        Control *control = &s->controls[i];
        for (; k && s->firsts[k - 1].controls > i; k--) {
            int32_t key = s->firsts[k - 1].key;
            if (track_of[key] >= 0)
                next[key >> 7] = track_of[key];
        }
        int32_t key = control->channel << 7 | control->program;
        int started = has_started[key] >= 0 && s->firsts[has_started[key]].controls <= i;
        control->track = started && track_of[key] >= 0 ? track_of[key] : next[control->channel];
        if (control->track >= 0) {
            Track *track = &s->tracks[control->track];
            *(control->number < 0 ? &track->bends : &track->controls) += 1;
        }
    }
}

/* Reads the notes until the end or the first damage. The offset is the place of the track in the file. */
static Result read_track(const uint8_t *data, int64_t size, int64_t offset, Score *s, int16_t shared[16])
{
    int32_t first[KEYS], last[KEYS], track_of[KEYS], has_started[KEYS];
    int16_t programs[16];
    int64_t tick = 0, i = 0, name = 0, name_len = 0, value;
    size_t first_track = s->n_tracks, first_control = s->n_controls, first_lyric = s->n_lyrics;
    int status = 0;
    memset(first, -1, sizeof first);
    memset(last, -1, sizeof last);
    memset(track_of, -1, sizeof track_of);
    memset(programs, -1, sizeof programs);
    memset(has_started, -1, sizeof has_started);
    s->n_pending = 0;
    s->n_firsts = 0;
    s->free = -1;

    while (i < size) {
        if (data[i] < 0x80)
            tick += data[i++];
        else {
            if (!read_varlen(data, size, &i, &value))
                break;
            tick += value;
        }
        if (i >= size)
            break;
        uint8_t byte = data[i];
        if (byte >= 0x80) {
            i++;
            if (byte == 0xFF) {
                if (i >= size)
                    break;
                uint8_t kind = data[i++];
                if (!read_varlen(data, size, &i, &value))
                    break;
                const uint8_t *body = data + i;
                int64_t place = i, length = value, there = length < size - i ? length : size - i;
                i += length;
                if (kind == 0x2F)
                    break;
                if (kind == 0x51 && length == 3) {
                    long us = 0;
                    for (int64_t k = 0; k < there; k++)
                        us = us << 8 | body[k];
                    if (us) {
                        Tempo *tempo = PUSH(s, tempos, n_tempos, cap_tempos);
                        if (!tempo)
                            return NO_MEMORY;
                        tempo->tick = tick;
                        tempo->bpm = 60000000.0 / (double)us;
                    }
                } else if (kind == 0x58 && length >= 2) {
                    if (there < 1)
                        break;
                    if (body[0]) {
                        if (there < 2)
                            break;
                        if (body[1] <= 7) {
                            Event *meter = PUSH(s, meters, n_meters, cap_meters);
                            if (!meter)
                                return NO_MEMORY;
                            meter->tick = tick;
                            meter->a = body[0];
                            meter->b = 1 << body[1];
                        }
                    }
                } else if (kind == 0x59 && length == 2) {
                    if (there < 1)
                        break;
                    int fifths = body[0] > 127 ? body[0] - 256 : body[0];
                    if (fifths >= -7 && fifths <= 7) {
                        if (there < 2)
                            break;
                        Event *key = PUSH(s, keys, n_keys, cap_keys);
                        if (!key)
                            return NO_MEMORY;
                        key->tick = tick;
                        key->a = fifths;
                        key->b = body[1] != 0;
                    }
                } else if (kind == 0x03 && !name_len && !is_blank(body, there)) {
                    name = offset + place;
                    name_len = there;
                } else if (kind == 0x05 && there && !s->only_notes) {
                    if (!add_words(PUSH(s, lyrics, n_lyrics, cap_lyrics), tick, offset + place, there))
                        return NO_MEMORY;
                } else if (kind == 0x06 && there && !s->only_notes) {
                    if (!add_words(PUSH(s, markers, n_markers, cap_markers), tick, offset + place, there))
                        return NO_MEMORY;
                }
                continue;
            }
            if (byte == 0xF0 || byte == 0xF7) {
                if (!read_varlen(data, size, &i, &value))
                    break;
                i += value;
                continue;
            }
            if (byte > 0xF0)
                continue;
            status = byte;
        } else if (!status)
            return NO_STATUS;

        int command = status >> 4, channel = status & 0x0F;
        if (command == 0xC || command == 0xD) {
            if (i >= size)
                break;
            int program = data[i++] & 0x7F;
            if (command == 0xC) {
                programs[channel] = (int16_t)program;
                if (shared[channel] < 0)
                    shared[channel] = (int16_t)program;
            }
            continue;
        }
        if (i + 1 >= size)
            break;
        int pitch = data[i] & 0x7F, velocity = data[i + 1] & 0x7F, key = channel << 7 | pitch;
        i += 2;
        if (command == 0x9 && velocity) {
            int32_t place = s->free;
            if (place >= 0)
                s->free = s->pending[place].next;
            else {
                if (!grow((void **)&s->pending, &s->cap_pending, s->n_pending + 1, sizeof *s->pending))
                    return NO_MEMORY;
                place = (int32_t)s->n_pending++;
            }
            Pending *note = &s->pending[place];
            int program = programs[channel] >= 0 ? programs[channel] : shared[channel] >= 0 ? shared[channel] : 0;
            int32_t *start = &has_started[channel << 7 | program];
            if (*start < 0 && !s->only_notes) {
                First *one = PUSH(s, firsts, n_firsts, cap_firsts);
                if (!one)
                    return NO_MEMORY;
                *start = (int32_t)s->n_firsts - 1;
                one->key = channel << 7 | program;
                one->controls = s->n_controls;
            }
            note->tick = tick;
            note->velocity = (uint8_t)velocity;
            note->program = (uint8_t)program;
            note->next = -1;
            if (first[key] < 0)
                first[key] = place;
            else
                s->pending[last[key]].next = place;
            last[key] = place;
        } else if (command == 0x8 || command == 0x9) {
            /* it ends every note of this pitch, except the ones that start at this very tick, which are the last */
            int32_t place = first[key];
            while (place >= 0 && s->pending[place].tick != tick) {
                Pending *pending = &s->pending[place];
                int32_t *track = &track_of[channel << 7 | pending->program];
                if (*track < 0) {
                    Track *made = PUSH(s, tracks, n_tracks, cap_tracks);
                    if (!made)
                        return NO_MEMORY;
                    *track = (int32_t)s->n_tracks - 1;
                    made->program = pending->program;
                    made->is_drum = channel == DRUM_CHANNEL;
                    made->count = made->controls = made->bends = 0;
                }
                Note *note = PUSH(s, notes, n_notes, cap_notes);
                if (!note)
                    return NO_MEMORY;
                note->start = pending->tick;
                note->end = tick;
                note->track = *track;
                note->pitch = (uint8_t)pitch;
                note->velocity = pending->velocity;
                note->program = pending->program;
                note->is_drum = channel == DRUM_CHANNEL;
                s->tracks[*track].count++;
                int32_t next = pending->next;
                pending->next = s->free;
                s->free = place;
                place = next;
            }
            first[key] = place;
        } else if ((command == 0xB || command == 0xE) && !s->only_notes) {
            Control *control = PUSH(s, controls, n_controls, cap_controls);
            if (!control)
                return NO_MEMORY;
            control->tick = tick;
            control->channel = (uint8_t)channel;
            control->program = (uint8_t)(programs[channel] >= 0 ? programs[channel] : shared[channel] >= 0 ? shared[channel] : 0);
            control->number = (int16_t)(command == 0xB ? pitch : -1);
            control->value = (int16_t)(command == 0xB ? velocity : (velocity << 7 | pitch) - 8192);
        }
    }
    place_controls(s, first_control, track_of, has_started);
    if (s->n_tracks > first_track)
        for (size_t t = first_lyric; t < s->n_lyrics; t++)
            s->lyrics[t].track = (int32_t)first_track;
    for (size_t t = first_track; t < s->n_tracks; t++) {
        s->tracks[t].name = name;
        s->tracks[t].name_len = name_len;
    }
    return OK;
}

static uint32_t big_endian(const uint8_t *data, int bytes)
{
    uint32_t value = 0;
    while (bytes--)
        value = value << 8 | *data++;
    return value;
}

/* Every tempo once, sorted, with its second. It starts at 120 if the file does not say anything else. */
static Result place_tempos(Score *s)
{
    Tempo *found = s->tempos, *tempos = malloc((s->n_tempos + 1) * sizeof *tempos);
    if (!tempos)
        return NO_MEMORY;
    size_t n = s->n_tempos, used = 1;
    for (size_t i = 1; i < n; i++) {  /* almost always sorted */
        Tempo tempo = found[i];
        size_t j = i;
        for (; j && tempo.tick < found[j - 1].tick; j--)
            found[j] = found[j - 1];
        found[j] = tempo;
    }
    tempos[0].tick = 0;
    tempos[0].bpm = 120.0;
    for (size_t i = 0; i < n; i++) {
        if (found[i].tick != tempos[used - 1].tick)
            used++;
        tempos[used - 1].tick = found[i].tick;
        tempos[used - 1].bpm = found[i].bpm;
    }
    for (size_t i = 0; i < used; i++) {
        tempos[i].sec_per_tick = 60.0 / (tempos[i].bpm * s->resolution);
        double step = i ? (double)(tempos[i].tick - tempos[i - 1].tick) * tempos[i - 1].sec_per_tick : 0.0;
        tempos[i].sec = i ? tempos[i - 1].sec + step : 0.0;
    }
    free(found);
    s->tempos = tempos;
    s->n_tempos = s->cap_tempos = used;
    return OK;
}

static double to_sec(const Score *s, int64_t tick, size_t *at)
{
    size_t i = *at;
    while (i + 1 < s->n_tempos && s->tempos[i + 1].tick <= tick)
        i++;
    while (i && s->tempos[i].tick > tick)
        i--;
    *at = i;
    return s->tempos[i].sec + (double)(tick - s->tempos[i].tick) * s->tempos[i].sec_per_tick;
}

static void write_rows(const Score *s, char *row)
{
    size_t at_start = 0, at_end = 0;
    for (size_t i = 0; i < s->n_notes; i++, row += ROW) {
        const Note *n = &s->notes[i];
        double start = to_sec(s, n->start, &at_start), end = to_sec(s, n->end, &at_end);
        int16_t pitch = n->pitch, velocity = n->velocity, program = n->program;
        memcpy(row + START, &n->start, 8);
        memcpy(row + END, &n->end, 8);
        memcpy(row + START_SEC, &start, 8);
        memcpy(row + END_SEC, &end, 8);
        memcpy(row + PITCH, &pitch, 2);
        memcpy(row + VELOCITY, &velocity, 2);
        memcpy(row + TRACK, &n->track, 4);
        memcpy(row + PROGRAM, &program, 2);
        row[IS_DRUM] = (char)n->is_drum;
    }
}

/* The controls, or the bends, of each track together, as rows of (tick, number, value) or (tick, value) */
static int write_controls(const Score *s, char *rows, int bends)
{
    int width = bends ? 10 : 12;
    char **place = malloc((s->n_tracks + 1) * sizeof *place);
    if (!place)
        return 0;
    for (size_t t = 0; t < s->n_tracks; t++) {
        place[t] = rows;
        rows += width * (bends ? s->tracks[t].bends : s->tracks[t].controls);
    }
    for (size_t i = 0; i < s->n_controls; i++) {
        const Control *control = &s->controls[i];
        if (control->track < 0 || (control->number < 0) != bends)
            continue;
        char *row = place[control->track];
        place[control->track] += width;
        memcpy(row, &control->tick, 8);
        if (!bends)
            memcpy(row + 8, &control->number, 2);
        memcpy(row + width - 2, &control->value, 2);
    }
    free(place);
    return 1;
}

static Result read_chunks(const uint8_t *data, int64_t size, int64_t i, Score *s)
{
    int16_t shared[16];
    memset(shared, -1, sizeof shared);
    while (i + 8 <= size) {
        int64_t length = big_endian(data + i + 4, 4), there = size - i - 8;
        if (!memcmp(data + i, "MTrk", 4)) {
            Result result = read_track(data + i + 8, length < there ? length : there, i + 8, s, shared);
            if (result)
                return result;
        }
        i += 8 + length;
    }
    return group_by_track(s);
}

static int append(PyObject *list, PyObject *item)
{
    if (!item)
        return 0;
    int failed = PyList_Append(list, item);
    Py_DECREF(item);
    return !failed;
}

PyDoc_STRVAR(parse_midi_doc,
"parse_midi(data, sort)\n--\n\n"
"The notes of a MIDI file as a bytearray of NOTE_DTYPE. With sort, by start and pitch, and nothing else is returned.\n"
"Without it, by track and start, as (resolution, rows, tracks, tempos, time signatures, key signatures, controls, "
"pitch bends, lyrics, markers).");

static PyObject *parse_midi(PyObject *self, PyObject *args)
{
    const char *text;
    Py_ssize_t size;
    int sort;
    (void)self;
    if (!PyArg_ParseTuple(args, "y#p", &text, &size, &sort))
        return NULL;
    const uint8_t *data = (const uint8_t *)text;
    int64_t start = -1;  /* tolerates RIFF (.rmi) wrappers */
    for (Py_ssize_t i = 0; i + 4 <= size && start < 0; i++)
        if (data[i] == 'M' && !memcmp(data + i, "MThd", 4))
            start = i;
    if (start < 0 || size < start + 14) {
        PyErr_SetString(PyExc_ValueError, "Not a MIDI file: the MThd header is missing.");
        return NULL;
    }
    Score s = {0};
    s.only_notes = sort;
    s.resolution = (int)big_endian(data + start + 12, 2);
    if (s.resolution & 0x8000) {
        PyErr_SetString(PyExc_ValueError, "MIDI files with SMPTE time division are not supported.");
        return NULL;
    }
    if (!s.resolution) {
        PyErr_SetString(PyExc_ValueError, "The resolution must be a positive number of ticks per quarter.");
        return NULL;
    }
    PyObject *rows = NULL, *tracks = NULL, *tempos = NULL, *meters = NULL, *keys = NULL, *all = NULL;
    PyObject *controls = NULL, *bends = NULL, *lyrics = NULL, *markers = NULL;
    Result result;
    Py_BEGIN_ALLOW_THREADS
    result = read_chunks(data, size, start + 8 + (int64_t)big_endian(data + start + 4, 4), &s);
    Py_END_ALLOW_THREADS
    if (result)
        goto done;

    if (!sort) {
        tracks = PyList_New(0);
        tempos = PyList_New(0);
        meters = PyList_New(0);
        keys = PyList_New(0);
        lyrics = PyList_New(0);
        markers = PyList_New(0);
        if (!tracks || !tempos || !meters || !keys || !lyrics || !markers)
            goto done;
        for (size_t t = 0; t < s.n_tracks; t++)
            if (!append(tracks, Py_BuildValue("(y#iOLLL)", text + s.tracks[t].name, (Py_ssize_t)s.tracks[t].name_len,
                                              s.tracks[t].program, s.tracks[t].is_drum ? Py_True : Py_False,
                                              (long long)s.tracks[t].count, (long long)s.tracks[t].controls,
                                              (long long)s.tracks[t].bends)))
                goto done;
        for (size_t t = 0; t < s.n_tempos; t++)
            if (!append(tempos, Py_BuildValue("(Ld)", (long long)s.tempos[t].tick, s.tempos[t].bpm)))
                goto done;
        for (size_t t = 0; t < s.n_meters; t++)
            if (!append(meters, Py_BuildValue("(Lii)", (long long)s.meters[t].tick, s.meters[t].a, s.meters[t].b)))
                goto done;
        for (size_t t = 0; t < s.n_keys; t++)
            if (!append(keys, Py_BuildValue("(Lis)", (long long)s.keys[t].tick, s.keys[t].a,
                                            s.keys[t].b ? "minor" : "major")))
                goto done;
        for (size_t t = 0; t < s.n_lyrics; t++)
            if (!append(lyrics, Py_BuildValue("(iLy#)", (int)s.lyrics[t].track, (long long)s.lyrics[t].tick,
                                              text + s.lyrics[t].place, (Py_ssize_t)s.lyrics[t].len)))
                goto done;
        for (size_t t = 0; t < s.n_markers; t++)
            if (!append(markers, Py_BuildValue("(Ly#)", (long long)s.markers[t].tick, text + s.markers[t].place,
                                               (Py_ssize_t)s.markers[t].len)))
                goto done;
        Py_ssize_t n_controls = 0, n_bends = 0;
        for (size_t t = 0; t < s.n_tracks; t++) {
            n_controls += (Py_ssize_t)s.tracks[t].controls;
            n_bends += (Py_ssize_t)s.tracks[t].bends;
        }
        controls = PyByteArray_FromStringAndSize(NULL, n_controls * 12);
        bends = PyByteArray_FromStringAndSize(NULL, n_bends * 10);
        if (!controls || !bends)
            goto done;
        if ((n_controls && !write_controls(&s, PyByteArray_AsString(controls), 0)) ||
            (n_bends && !write_controls(&s, PyByteArray_AsString(bends), 1))) {
            result = NO_MEMORY;
            goto done;
        }
    }
    rows = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)s.n_notes * ROW);
    if (!rows)
        goto done;
    char *target = PyByteArray_AsString(rows);
    Py_BEGIN_ALLOW_THREADS
    if (sort && s.n_notes) {
        Note *spare = malloc(s.n_notes * sizeof *spare);
        if (spare)
            merge_sort(s.notes, spare, s.n_notes, 1);
        else
            result = NO_MEMORY;
        free(spare);
    }
    if (!result)
        result = place_tempos(&s);
    if (!result)
        write_rows(&s, target);
    Py_END_ALLOW_THREADS
    if (result)
        goto done;
    if (sort) {
        all = rows;
        Py_INCREF(all);
    } else
        all = Py_BuildValue("(iOOOOOOOOO)", s.resolution, rows, tracks, tempos, meters, keys, controls, bends, lyrics,
                            markers);

done:
    if (result == NO_MEMORY)
        PyErr_NoMemory();
    else if (result == NO_STATUS)
        PyErr_SetString(PyExc_ValueError, "MIDI data without a status byte.");
    free_score(&s);
    Py_XDECREF(rows);
    Py_XDECREF(tracks);
    Py_XDECREF(tempos);
    Py_XDECREF(meters);
    Py_XDECREF(keys);
    Py_XDECREF(controls);
    Py_XDECREF(bends);
    Py_XDECREF(lyrics);
    Py_XDECREF(markers);
    return all;
}

/* ------------------------------------------------------------------ tokens */
typedef struct {
    char *data;
    size_t size, capacity;
} Text;

/* Leaves place for one more note, or for any other short group of tokens */
static inline int room(Text *text, size_t more)
{
    return grow((void **)&text->data, &text->capacity, text->size + more + 512, 1);
}

static inline void put_text(Text *text, const char *token, size_t length)
{
    memcpy(text->data + text->size, token, length);
    text->size += length;
}

static void put(Text *text, const char *key, size_t length, int64_t value)
{
    char digits[24];
    int n = 0;
    uint64_t rest = value < 0 ? (uint64_t)-value : (uint64_t)value;
    put_text(text, key, length);
    if (value < 0)
        text->data[text->size++] = '-';
    do
        digits[n++] = (char)('0' + rest % 10);
    while (rest /= 10);
    while (n)
        text->data[text->size++] = digits[--n];
}

#define PUT(text, key, value) put(text, key, sizeof key - 1, value)
#define WORD(text, token) put_text(text, token, sizeof token - 1)

/* A note in its bar. The place is the same as the start if the notes are not quantized. */
typedef struct {
    int64_t start, place, end, bar;
    int32_t track;
    uint8_t pitch, velocity, program, is_drum;
} Placed;

typedef struct {
    int64_t start, end;
    int num, den;
} Bar;

typedef struct {
    Note *read;
    Placed *notes;
    size_t n_notes;
    Bar *bars;
    size_t n_bars, cap_bars;
    Event *meters, *lengths;
    size_t n_meters, n_lengths;
    Score s;  /* only the resolution and the tempos */
    char **bpms;  /* the text of each tempo */
    int per_whole, unit;
    const char *programs;  /* 128 marks, or NULL for all of them */
    const char *orders;  /* the order of the tracks in each window of MMM */
    Py_ssize_t n_orders;
    int options[5];
} Piece;

/* The result of each tokenizer: 1 if it worked, 0 without memory and -1 if a bar has no length, which Python reports */
typedef int (*Writer)(const Piece *, Text *);

static inline int is_chosen(const Piece *p, const Placed *note)
{
    return !p->programs || p->programs[note->program];
}

static inline int64_t nearest(double value)
{
    return (int64_t)nearbyint(value);  /* halves go to the even one, as in Python */
}

/* The start of a note moved to the closest subdivision of its bar */
static int64_t snap(int64_t tick, const Bar *bar, double step)
{
    int64_t near = (int64_t)((double)(tick - bar->start) / step), best = bar->start, distance = INT64_MAX;
    for (int64_t k = near > 0 ? near - 1 : 0; k <= near + 2; k++) {
        int64_t line = bar->start + nearest((double)k * step);
        if (line >= bar->end)
            break;
        int64_t d = line > tick ? line - tick : tick - line;
        if (d < distance) {
            distance = d;
            best = line;
        }
    }
    return best;
}

/* Makes the bars, as ScoreData.bars does, and puts each note in its own */
static int place_notes(Piece *p)
{
    int64_t end = 0;
    size_t i = 0;
    double step = p->per_whole ? 4.0 * p->s.resolution / p->per_whole : 0;
    for (size_t n = 0; n < p->n_notes; n++)
        if (p->read[n].end > end)
            end = p->read[n].end;
    for (size_t m = 0; m < p->n_meters && end; m++) {
        const Event *meter = &p->meters[m];
        double length = (double)((int64_t)meter->a * 4 * p->s.resolution) / meter->b;
        int last = m + 1 == p->n_meters;
        int64_t limit = last || p->meters[m + 1].tick > end ? end : p->meters[m + 1].tick;
        for (int64_t k = 0;; k++) {
            int64_t start = meter->tick + nearest((double)k * length);
            if (start >= limit)
                break;
            Bar *bar = PUSH(p, bars, n_bars, cap_bars);
            if (!bar)
                return 0;
            bar->start = start;
            bar->end = meter->tick + nearest((double)(k + 1) * length);
            if (!last && bar->end > p->meters[m + 1].tick)
                bar->end = p->meters[m + 1].tick;
            if (bar->end <= start)
                return -1;
            bar->num = meter->a;
            bar->den = meter->b;
            for (; i < p->n_notes && p->read[i].start < bar->end; i++) {
                const Note *note = &p->read[i];
                Placed *placed = &p->notes[i];
                placed->start = note->start;
                placed->place = step > 0 ? snap(note->start, bar, step) : note->start;
                placed->end = note->end + placed->place - note->start;
                placed->bar = (int64_t)p->n_bars - 1;
                placed->track = note->track;
                placed->pitch = note->pitch;
                placed->velocity = note->velocity;
                placed->program = note->program;
                placed->is_drum = note->is_drum;
            }
        }
    }
    return 1;
}

static size_t tempo_at(const Piece *p, int64_t tick, size_t at)
{
    while (at + 1 < p->s.n_tempos && p->s.tempos[at + 1].tick <= tick)
        at++;
    while (at && p->s.tempos[at].tick > tick)
        at--;
    return at;
}

/* The value of the closest note length */
static int64_t length_of(const Piece *p, const Placed *note)
{
    int64_t best = 0, distance = INT64_MAX, ticks = note->end - note->place;
    for (size_t i = 0; i < p->n_lengths; i++) {
        int64_t d = p->lengths[i].tick > ticks ? p->lengths[i].tick - ticks : ticks - p->lengths[i].tick;
        if (d < distance) {
            distance = d;
            best = p->lengths[i].a;
        }
    }
    return best;
}

static int64_t position_of(const Piece *p, const Placed *note)
{
    return (int64_t)((double)(note->place - p->bars[note->bar].start) / p->unit);
}

/* Options: velocity */
static int write_remi(const Piece *p, Text *text)
{
    int64_t bar = -1, position = -1;
    int program = -1;
    double bpm = -1;
    size_t tempo = 0;
    for (size_t i = 0; i < p->n_notes; i++) {
        const Placed *note = &p->notes[i];
        if (!is_chosen(p, note))
            continue;
        if (!room(text, 0))
            return 0;
        if (note->bar != bar) {
            bar = note->bar;
            position = -1;
            PUT(text, "BAR=", bar);
            PUT(text, " TIME_SIG=", p->bars[bar].num);
            PUT(text, "/", p->bars[bar].den);
            WORD(text, " ");
        }
        int64_t sub_beat = position_of(p, note);
        if (sub_beat != position) {
            position = sub_beat;
            tempo = tempo_at(p, note->start, tempo);
            PUT(text, "SUB_BEAT=", sub_beat);
            WORD(text, " ");
            if (p->s.tempos[tempo].bpm != bpm) {
                bpm = p->s.tempos[tempo].bpm;
                PUT(text, "TEMPO=", (int64_t)bpm);
                WORD(text, " ");
            }
        }
        if (note->program != program) {
            program = note->program;
            PUT(text, "INST=", program);
            WORD(text, " ");
        }
        PUT(text, "PITCH=", note->pitch);
        PUT(text, " DUR=", length_of(p, note));
        if (p->options[0])
            PUT(text, " VELOCITY=", note->velocity);
        WORD(text, " ");
    }
    return 1;
}

static int write_octuple(const Piece *p, Text *text)
{
    size_t tempo = 0;
    for (size_t i = 0; i < p->n_notes; i++) {
        const Placed *note = &p->notes[i];
        if (!is_chosen(p, note))
            continue;
        if (!room(text, 0))
            return 0;
        const Bar *bar = &p->bars[note->bar];
        int64_t length = nearest((double)(note->end - note->place) / p->unit);
        tempo = tempo_at(p, note->start, tempo);
        PUT(text, "BAR=", note->bar);
        PUT(text, " POSITION=", nearest((double)(note->place - bar->start) / p->unit));
        PUT(text, " INST=", note->is_drum ? 128 : note->program);
        PUT(text, " PITCH=", note->pitch);
        PUT(text, " DURATION=", length > 1 ? length : 1);
        PUT(text, " VELOCITY=", note->velocity);
        PUT(text, " TIME_SIG=", bar->num);
        PUT(text, "/", bar->den);
        PUT(text, " TEMPO=", nearest(p->s.tempos[tempo].bpm));
        WORD(text, " ");
    }
    return 1;
}

/* Options: velocity, chord, rest */
static int write_cpword(const Piece *p, Text *text)
{
    int64_t bar = -1, position = -1, bar_position = 0;
    size_t tempo = 0;
    for (size_t i = 0; i < p->n_notes; i++) {
        const Placed *note = &p->notes[i];
        if (!is_chosen(p, note))
            continue;
        if (!room(text, 512))
            return 0;
#define END_GROUP                                                                                                     \
    do {                                                                                                              \
        if (p->options[1])                                                                                            \
            WORD(text, "CHORD=NONE ");                                                                                \
        if (p->options[2])                                                                                            \
            WORD(text, "REST=NONE ");                                                                                 \
    } while (0)
        if (note->bar != bar) {
            for (int64_t b = bar < 0 ? 0 : bar; b < note->bar; b++)
                bar_position += nearest((double)(p->bars[b].end - p->bars[b].start) / p->unit);
            bar = note->bar;
            position = -1;
            PUT(text, "FAMILY=METRIC BAR=", bar);
            PUT(text, " PITCH=NONE VELOCITY=NONE DURATION=NONE PROGRAM=NONE TEMPO=NONE TIME_SIG=", p->bars[bar].num);
            PUT(text, "/", p->bars[bar].den);
            WORD(text, " ");
            END_GROUP;
        }
        int64_t sub_beat = position_of(p, note);
        if (sub_beat != position) {
            position = sub_beat;
            tempo = tempo_at(p, note->start, tempo);
            PUT(text, "FAMILY=METRIC POSITION=", bar_position + sub_beat);
            PUT(text, " PITCH=NONE VELOCITY=NONE DURATION=NONE PROGRAM=NONE TEMPO=", (int64_t)p->s.tempos[tempo].bpm);
            WORD(text, " TIME_SIG=NONE ");
            END_GROUP;
        }
        PUT(text, "FAMILY=NOTE POSITION=NONE PITCH=", note->pitch);
        if (p->options[0])
            PUT(text, " VELOCITY=", note->velocity);
        else
            WORD(text, " VELOCITY=NONE");
        PUT(text, " DURATION=", length_of(p, note));
        PUT(text, " PROGRAM=", note->program);
        WORD(text, " TEMPO=NONE TIME_SIG=NONE ");
        END_GROUP;
#undef END_GROUP
    }
    return 1;
}

/* An event of a performance, or of a bar of MMM. They are sorted by time, first the ends, and then by the order. */
typedef struct {
    int64_t time;
    int32_t order;
    uint8_t is_on, pitch, velocity;
} Moment;

static int compare_moments(const void *a, const void *b)
{
    const Moment *x = a, *y = b;
    if (x->time != y->time)
        return x->time < y->time ? -1 : 1;
    if (x->is_on != y->is_on)
        return x->is_on - y->is_on;
    return (x->order > y->order) - (x->order < y->order);
}

/* Most of them are already in their place */
static void sort_moments(Moment *moments, size_t n)
{
    if (n > 64) {
        qsort(moments, n, sizeof *moments, compare_moments);
        return;
    }
    for (size_t i = 1; i < n; i++) {
        Moment moment = moments[i];
        size_t j = i;
        for (; j && compare_moments(&moment, &moments[j - 1]) < 0; j--)
            moments[j] = moments[j - 1];
        moments[j] = moment;
    }
}

/* In steps of 10 ms */
static int64_t steps_at(const Piece *p, int64_t tick, size_t *at)
{
    return nearest(to_sec(&p->s, tick, at) * 100);
}

/* Options: velocity */
static int write_music_transformer(const Piece *p, Text *text)
{
    size_t n = 0, at = 0;
    Moment *moments = malloc((2 * p->n_notes + 1) * sizeof *moments);
    if (!moments)
        return 0;
    for (size_t i = 0; i < p->n_notes; i++) {
        const Placed *note = &p->notes[i];
        if (note->is_drum || !is_chosen(p, note))
            continue;
        int64_t start = steps_at(p, note->place, &at), end = steps_at(p, note->end, &at);
        int velocity = note->velocity * 32 / 128;
        moments[n++] = (Moment){start, note->pitch << 8 | velocity, 1, note->pitch, (uint8_t)velocity};
        moments[n++] = (Moment){end > start ? end : start + 1, note->pitch << 8, 0, note->pitch, 0};
    }
    sort_moments(moments, n);
    int64_t now = 0;
    int velocity = -1, worked = 1;
    for (size_t i = 0; i < n && worked; i++) {
        for (; now < moments[i].time && worked; ) {
            int64_t shift = moments[i].time - now < 100 ? moments[i].time - now : 100;
            worked = room(text, 0);
            if (!worked)
                break;
            PUT(text, "TIME_SHIFT=", shift);
            WORD(text, " ");
            now += shift;
        }
        if (!worked || !(worked = room(text, 0)))
            break;
        if (moments[i].is_on && p->options[0] && moments[i].velocity != velocity) {
            velocity = moments[i].velocity;
            PUT(text, "VELOCITY=", velocity);
            WORD(text, " ");
        }
        if (moments[i].is_on)
            PUT(text, "NOTE_ON=", moments[i].pitch);
        else
            PUT(text, "NOTE_OFF=", moments[i].pitch);
        WORD(text, " ");
    }
    free(moments);
    return worked;
}

static void put_delta(const Piece *p, Text *text, const Bar *bar, int64_t start, int64_t end)
{
    int64_t delta = nearest((double)(end - bar->start) / p->unit) - nearest((double)(start - bar->start) / p->unit);
    if (delta) {
        PUT(text, "TIME_DELTA=", delta);
        WORD(text, " ");
    }
}

/* What each track has in each bar, which is in several windows of MMM, and in the tokens of a whole bar of BEAT */
typedef struct {
    Text text;
    size_t *ends;  /* of each bar */
    int64_t *counts;  /* how many notes there are until each bar */
    int program;
} Part;

static void free_parts(Part *parts, size_t n)
{
    for (size_t i = 0; parts && i < n; i++) {
        free(parts[i].text.data);
        free(parts[i].ends);
        free(parts[i].counts);
    }
    free(parts);
}

static int put_part(const Part *part, size_t bar, Text *text)
{
    size_t start = bar ? part->ends[bar - 1] : 0, length = part->ends[bar] - start;
    if (!room(text, length))
        return 0;
    if (length)
        put_text(text, part->text.data + start, length);
    return 1;
}

/* The notes of a track in every bar. Option 0: velocity */
static int write_mmm_part(const Piece *p, Part *part, const Placed **notes, size_t n, Moment *moments)
{
    size_t i = 0;
    for (size_t b = 0; b < p->n_bars; b++) {
        const Bar *bar = &p->bars[b];
        size_t first = i, m = 0;
        int64_t last = bar->start;
        for (; i < n && notes[i]->bar == (int64_t)b; i++) {
            int32_t order = (int32_t)(i - first);
            moments[m++] = (Moment){notes[i]->place, order, 1, notes[i]->pitch, notes[i]->velocity};
            moments[m++] = (Moment){notes[i]->end, order, 0, notes[i]->pitch, 0};
        }
        sort_moments(moments, m);
        for (size_t k = 0; k < m; k++) {
            if (!room(&part->text, 0))
                return 0;
            put_delta(p, &part->text, bar, last, moments[k].time);
            last = moments[k].time;
            if (moments[k].is_on) {
                PUT(&part->text, "NOTE_ON=", moments[k].pitch);
                if (p->options[0])
                    PUT(&part->text, " VELOCITY=", moments[k].velocity);
            } else
                PUT(&part->text, "NOTE_OFF=", moments[k].pitch);
            WORD(&part->text, " ");
        }
        if (!room(&part->text, 0))
            return 0;
        if (last < bar->end)
            put_delta(p, &part->text, bar, last, bar->end);
        WORD(&part->text, "BAR_END ");
        part->ends[b] = part->text.size;
        part->counts[b + 1] = (int64_t)i;
    }
    return 1;
}

/* Options: velocity, window (0 for the whole piece), hop, time signature, and 1 for the tempo plus 2 for the density.
 * The text of the windows starts without PIECE_START and its previous tokens, which are written by Python: \x01 marks them. */
static int write_mmm(const Piece *p, Text *text)
{
    size_t n_tracks = 0, n_parts = 0;
    int worked = 0;
    for (size_t i = 0; i < p->n_notes; i++)
        if ((size_t)p->notes[i].track >= n_tracks)
            n_tracks = (size_t)p->notes[i].track + 1;
    Part *parts = calloc(n_tracks + 1, sizeof *parts);
    const Placed **notes = malloc((p->n_notes + 1) * sizeof *notes);
    Moment *moments = malloc((2 * p->n_notes + 1) * sizeof *moments);
    if (!parts || !notes || !moments)
        goto end;
    for (size_t t = 0; t < n_tracks; t++) {
        size_t n = 0;
        for (size_t i = 0; i < p->n_notes; i++)
            if ((size_t)p->notes[i].track == t)
                notes[n++] = &p->notes[i];
        if (!n || !is_chosen(p, notes[0]))
            continue;
        Part *part = &parts[n_parts++];
        part->program = notes[0]->program;
        part->ends = malloc((p->n_bars + 1) * sizeof *part->ends);
        part->counts = calloc(p->n_bars + 1, sizeof *part->counts);
        if (!part->ends || !part->counts || !write_mmm_part(p, part, notes, n, moments))
            goto end;
    }
    size_t size = p->options[1] ? (size_t)p->options[1] : p->n_bars, hop = p->options[1] ? (size_t)p->options[2] : 1;
    size_t windows = p->n_bars > size ? (p->n_bars - size) / hop + 1 : 1, tempo = 0;
    if (p->orders && (size_t)p->n_orders != windows * n_parts * sizeof(int32_t))
        goto end;
    for (size_t w = 0; w < windows; w++) {
        size_t first = w * hop, stop = first + size < p->n_bars ? first + size : p->n_bars;
        if (!room(text, 0))
            goto end;
        WORD(text, "\x01");
        if (first < p->n_bars) {
            if (p->options[3]) {
                PUT(text, "TIME_SIG=", p->bars[first].num);
                PUT(text, "/", p->bars[first].den);
                WORD(text, " ");
            }
            if (p->options[4] & 1) {
                tempo = tempo_at(p, p->bars[first].start, tempo);
                WORD(text, "TEMPO=");
                put_text(text, p->bpms[tempo], strlen(p->bpms[tempo]));
                WORD(text, " ");
            }
        }
        for (size_t k = 0; k < n_parts; k++) {
            int32_t chosen = (int32_t)k;
            if (p->orders)
                memcpy(&chosen, p->orders + (w * n_parts + k) * sizeof chosen, sizeof chosen);
            if (chosen < 0 || (size_t)chosen >= n_parts || !room(text, 0))
                goto end;
            PUT(text, "TRACK_START INST=", parts[chosen].program);
            WORD(text, " ");
            if (p->options[4] & 2) {
                PUT(text, "DENSITY=", parts[chosen].counts[stop] - parts[chosen].counts[first]);
                WORD(text, " ");
            }
            for (size_t b = first; b < stop; b++) {
                if (!room(text, 0))
                    goto end;
                WORD(text, "BAR_START ");
                if (p->options[3] && b > first &&
                    (p->bars[b].num != p->bars[b - 1].num || p->bars[b].den != p->bars[b - 1].den)) {
                    PUT(text, "TIME_SIG=", p->bars[b].num);
                    PUT(text, "/", p->bars[b].den);
                    WORD(text, " ");
                }
                if (!put_part(&parts[chosen], b, text))
                    goto end;
            }
            if (!room(text, 0))
                goto end;
            WORD(text, "TRACK_END ");
        }
        if (n_parts)
            text->size--;
        WORD(text, "\n");
    }
    worked = 1;
end:
    free_parts(parts, n_tracks);
    free(notes);
    free(moments);
    return worked;
}

/* The arrival times of the Anticipatory Music Transformer */
static int write_anticipation(const Piece *p, Text *text)
{
    size_t at = 0;
    for (size_t i = 0; i < p->n_notes; i++) {
        const Placed *note = &p->notes[i];
        if (!is_chosen(p, note))
            continue;
        if (!room(text, 0))
            return 0;
        double start = to_sec(&p->s, note->place, &at), end = to_sec(&p->s, note->end, &at);
        int64_t length = nearest((end - start) * 100);
        PUT(text, "TIME=", nearest(start * 100));
        PUT(text, " DUR=", length < 999 ? length : 999);
        PUT(text, " NOTE=", note->is_drum ? 128 : note->program);
        PUT(text, "-", note->pitch);
        WORD(text, " ");
    }
    return 1;
}

/* The performance-timed tokens of Agogic. The notes that start together are in the order of their tracks and pitches. */
static int compare_agogic(const void *a, const void *b)
{
    const int64_t *x = a, *y = b;
    for (int i = 0; i < 4; i++)
        if (x[i] != y[i])
            return x[i] < y[i] ? -1 : 1;
    return 0;
}

static int write_agogic(const Piece *p, Text *text)
{
    size_t n = 0, at = 0;
    int64_t (*rows)[4] = malloc((p->n_notes + 1) * sizeof *rows), now = 0, track = -1;
    int worked = 1;
    if (!rows)
        return 0;
    for (size_t i = 0; i < p->n_notes; i++)
        if (is_chosen(p, &p->notes[i])) {
            rows[n][0] = steps_at(p, p->notes[i].place, &at);
            rows[n][1] = p->notes[i].track;
            rows[n][2] = p->notes[i].pitch;
            rows[n++][3] = (int64_t)i;
        }
    qsort(rows, n, sizeof *rows, compare_agogic);
    for (size_t i = 0; i < n; i++) {
        const Placed *note = &p->notes[rows[i][3]];
        while (now < rows[i][0]) {
            int64_t shift = rows[i][0] - now < 100 ? rows[i][0] - now : 100;
            if (!(worked = room(text, 0)))
                goto end;
            PUT(text, "TSHIFT=", shift - 1);
            WORD(text, " ");
            now += shift;
        }
        if (!(worked = room(text, 0)))
            goto end;
        if (note->track != track) {
            track = note->track;
            PUT(text, "TRACK=", track);
            PUT(text, " PROG=", note->is_drum ? 128 : note->program);
            WORD(text, " ");
        }
        double start = to_sec(&p->s, note->place, &at), end = to_sec(&p->s, note->end, &at);
        int64_t length = nearest((end - start) * 100);
        PUT(text, "PITCH=", note->pitch);
        PUT(text, " DUR=", length < 1 ? 0 : length > 200 ? 199 : length - 1);
        PUT(text, " VEL=", note->velocity * 32 / 128);
        WORD(text, " ");
    }
end:
    free(rows);
    return worked;
}

/* BEAT: what each pitch does in each beat, with 4 steps per quarter */
#define BEAT_STEPS 4
typedef struct {
    int64_t start, end;
    uint8_t pitch, velocity;
} Held;

static int write_beat_part(const Piece *p, Part *part, Held *notes, size_t n, const int64_t *steps, Held *active)
{
    size_t i = 0, n_active = 0;
    PUT(&part->text, "INS=", part->program);
    WORD(&part->text, " ");
    for (size_t b = 0; b < p->n_bars; b++) {
        if (b) {
            if (!room(&part->text, 0))
                return 0;
            PUT(&part->text, "INS=", part->program);
            WORD(&part->text, " ");
        }
        for (int64_t beat = steps[b]; beat < steps[b + 1]; beat += BEAT_STEPS) {
            int64_t stop = beat + BEAT_STEPS < steps[b + 1] ? beat + BEAT_STEPS : steps[b + 1];
            uint8_t state[128][BEAT_STEPS], velocity[128][BEAT_STEPS];
            while (i < n && notes[i].start < stop)
                active[n_active++] = notes[i++];
            if (!room(&part->text, 128 * 40))
                return 0;
            WORD(&part->text, "BEAT ");
            if (!n_active) {
                WORD(&part->text, "REST ");
                continue;
            }
            memset(state, 0, sizeof state);
            memset(velocity, 0, sizeof velocity);
            size_t kept = 0;
            for (size_t k = 0; k < n_active; k++) {
                const Held held = active[k];
                for (int64_t t = held.start > beat ? held.start : beat; t < held.end && t < stop; t++)
                    if (t == held.start || state[held.pitch][t - beat] != 1) {
                        state[held.pitch][t - beat] = t == held.start ? 1 : 2;
                        velocity[held.pitch][t - beat] = held.velocity;
                    }
                if (held.end > stop)
                    active[kept++] = held;
            }
            n_active = kept;
            int previous = -1;
            for (int pitch = 127; pitch >= 0; pitch--) {
                int pattern = 0, sum = 0, count = 0;
                for (int t = 0; t < BEAT_STEPS; t++) {
                    pattern = 3 * pattern + state[pitch][t];
                    sum += velocity[pitch][t];
                    count += state[pitch][t] != 0;
                }
                if (!count)
                    continue;
                PUT(&part->text, "PIT=", previous < 0 ? pitch : previous - pitch);
                PUT(&part->text, " PAT=", pattern);
                PUT(&part->text, " VEL=", nearest((double)sum / count));
                WORD(&part->text, " ");
                previous = pitch;
            }
        }
        part->ends[b] = part->text.size;
    }
    return 1;
}

static int write_beat(const Piece *p, Text *text)
{
    double unit = (double)p->s.resolution / BEAT_STEPS, bpm = -1;
    int worked = 0;
    size_t n_parts = 0, tempo = 0;
    Part *parts = calloc(129, sizeof *parts);
    Held *notes = malloc((p->n_notes + 1) * sizeof *notes), *active = malloc((p->n_notes + 1) * sizeof *active);
    int64_t *steps = malloc((p->n_bars + 1) * sizeof *steps);  /* the first step of each bar */
    if (!parts || !notes || !active || !steps)
        goto end;
    steps[0] = 0;
    for (size_t b = 0; b < p->n_bars; b++) {
        int64_t length = nearest((double)(p->bars[b].end - p->bars[b].start) / unit);
        steps[b + 1] = steps[b] + (length > 1 ? length : 1);
    }
    for (int program = 0; program <= 128; program++) {
        size_t n = 0;
        for (size_t i = 0; i < p->n_notes; i++) {
            const Placed *note = &p->notes[i];
            if ((note->is_drum ? 128 : note->program) != program || !is_chosen(p, note))
                continue;
            size_t bar = (size_t)note->bar;
            Held *held = &notes[n++];
            int64_t total = steps[p->n_bars];
            held->start = steps[bar] + nearest((double)(note->place - p->bars[bar].start) / unit);
            held->start = held->start < total ? held->start : total - 1;
            while (bar + 1 < p->n_bars && p->bars[bar + 1].start <= note->end)
                bar++;
            held->end = steps[bar] + nearest((double)(note->end - p->bars[bar].start) / unit);
            held->end = held->end > held->start ? held->end : held->start + 1;
            held->end = held->end < total ? held->end : total;
            held->pitch = note->pitch;
            held->velocity = note->velocity;
        }
        if (!n)
            continue;
        Part *part = &parts[n_parts++];
        part->program = program;
        part->ends = malloc((p->n_bars + 1) * sizeof *part->ends);
        if (!part->ends || !room(&part->text, 0) || !write_beat_part(p, part, notes, n, steps, active))
            goto end;
    }
    for (size_t b = 0; b < p->n_bars && n_parts; b++) {
        const Bar *bar = &p->bars[b];
        if (!room(text, 0))
            goto end;
        WORD(text, "BAR ");
        if (!b || bar->num != bar[-1].num || bar->den != bar[-1].den) {
            PUT(text, "TIME_SIG=", bar->num);
            PUT(text, "/", bar->den);
            WORD(text, " ");
        }
        tempo = tempo_at(p, bar->start, tempo);
        if (p->s.tempos[tempo].bpm != bpm) {
            bpm = p->s.tempos[tempo].bpm;
            PUT(text, "TEMPO=", nearest(bpm));
            WORD(text, " ");
        }
        for (size_t k = 0; k < n_parts; k++)
            if (!put_part(&parts[k], b, text))
                goto end;
    }
    worked = 1;
end:
    free_parts(parts, 129);
    free(notes);
    free(active);
    free(steps);
    return worked;
}

static const struct {
    const char *name;
    Writer write;
} WRITERS[] = {
    {"remi", write_remi}, {"octuple", write_octuple}, {"cpword", write_cpword}, {"mmm", write_mmm},
    {"music_transformer", write_music_transformer}, {"anticipation", write_anticipation}, {"agogic", write_agogic},
    {"beat", write_beat}, {NULL, NULL},
};

/* A list of (tick, a, b) */
static Event *read_events(PyObject *list, size_t *n)
{
    Py_ssize_t size = PyList_Size(list);
    if (size < 0)
        return NULL;
    Event *events = calloc((size_t)size + 1, sizeof *events);
    if (!events) {
        PyErr_NoMemory();
        return NULL;
    }
    for (Py_ssize_t i = 0; i < size; i++) {
        long long tick;
        PyObject *item = PyList_GetItem(list, i);
        if (!item || !PyArg_ParseTuple(item, "Lii", &tick, &events[i].a, &events[i].b)) {
            free(events);
            return NULL;
        }
        events[i].tick = tick;
    }
    *n = (size_t)size;
    return events;
}

PyDoc_STRVAR(tokenize_doc,
"tokenize(name, rows, resolution, tempos, meters, lengths, per_whole, unit, programs, orders, options)\n--\n\n"
"The tokens of the rows of parse_midi, or None if only the version in Python can say what is wrong.\n"
"per_whole are the subdivisions to quantize the notes, or 0. unit are the ticks of the positions.");

static PyObject *tokenize(PyObject *self, PyObject *args)
{
    PyObject *rows, *tempos, *meters, *lengths, *result = NULL;
    const char *name;
    Py_ssize_t n_programs = 0;
    Piece p = {0};
    Text text = {0};
    Writer write = NULL;
    Note *spare = NULL;
    int done = 0;
    (void)self;
    if (!PyArg_ParseTuple(args, "sO!iO!O!O!iiz#z#(iiiii)", &name, &PyByteArray_Type, &rows, &p.s.resolution, &PyList_Type,
                          &tempos, &PyList_Type, &meters, &PyList_Type, &lengths, &p.per_whole, &p.unit, &p.programs,
                          &n_programs, &p.orders, &p.n_orders, &p.options[0], &p.options[1], &p.options[2],
                          &p.options[3], &p.options[4]))
        return NULL;
    for (int i = 0; WRITERS[i].name; i++)
        if (!strcmp(WRITERS[i].name, name))
            write = WRITERS[i].write;
    if (!write || (p.programs && n_programs != 128) || p.unit <= 0 || p.per_whole < 0 || p.s.resolution <= 0 ||
        p.options[1] < 0 || p.options[2] < 0 || (write == write_mmm && p.options[1] && !p.options[2])) {
        PyErr_SetString(PyExc_ValueError, "The arguments of the tokenizer are not valid.");
        return NULL;
    }
    p.meters = read_events(meters, &p.n_meters);
    p.lengths = p.meters ? read_events(lengths, &p.n_lengths) : NULL;
    if (!p.lengths)
        goto end;
    p.s.n_tempos = (size_t)PyList_Size(tempos);
    p.s.tempos = calloc(p.s.n_tempos + 1, sizeof *p.s.tempos);
    p.n_notes = (size_t)(PyByteArray_Size(rows) / ROW);
    p.read = malloc((p.n_notes + 1) * sizeof *p.read);
    p.notes = malloc((p.n_notes + 1) * sizeof *p.notes);
    spare = malloc((p.n_notes + 1) * sizeof *spare);
    if (!p.s.tempos || !p.read || !p.notes || !spare) {
        PyErr_NoMemory();
        goto end;
    }
    for (size_t i = 0; i < p.s.n_tempos; i++) {
        long long tick;
        if (!PyArg_ParseTuple(PyList_GetItem(tempos, (Py_ssize_t)i), "Ld", &tick, &p.s.tempos[i].bpm))
            goto end;
        p.s.tempos[i].tick = tick;
    }
    if (place_tempos(&p.s)) {
        PyErr_NoMemory();
        goto end;
    }
    if (write == write_mmm) {
        p.bpms = calloc(p.s.n_tempos, sizeof *p.bpms);
        for (size_t i = 0; p.bpms && i < p.s.n_tempos; i++)
            if (!(p.bpms[i] = PyOS_double_to_string(p.s.tempos[i].bpm, 'r', 0, Py_DTSF_ADD_DOT_0, NULL)))
                goto end;
        if (!p.bpms) {
            PyErr_NoMemory();
            goto end;
        }
    }
    const char *row = PyByteArray_AsString(rows);
    for (size_t i = 0; i < p.n_notes; i++, row += ROW) {
        int16_t pitch, velocity, program;
        memcpy(&p.read[i].start, row + START, 8);
        memcpy(&p.read[i].end, row + END, 8);
        memcpy(&pitch, row + PITCH, 2);
        memcpy(&velocity, row + VELOCITY, 2);
        memcpy(&p.read[i].track, row + TRACK, 4);
        memcpy(&program, row + PROGRAM, 2);
        p.read[i].pitch = (uint8_t)(pitch & 0x7F);
        p.read[i].velocity = (uint8_t)(velocity & 0x7F);
        p.read[i].program = (uint8_t)(program & 0x7F);
        p.read[i].is_drum = row[IS_DRUM] != 0;
    }
    Py_BEGIN_ALLOW_THREADS
    merge_sort(p.read, spare, p.n_notes, 0);
    done = place_notes(&p);
    if (done > 0)
        done = write(&p, &text);
    Py_END_ALLOW_THREADS
    if (done > 0)
        result = PyUnicode_DecodeASCII(text.data ? text.data : "", (Py_ssize_t)text.size, NULL);
    else if (done < 0) {
        result = Py_None;
        Py_INCREF(result);
    } else
        PyErr_NoMemory();

end:
    for (size_t i = 0; p.bpms && i < p.s.n_tempos; i++)
        PyMem_Free(p.bpms[i]);
    free(p.bpms);
    free(p.meters);
    free(p.lengths);
    free(p.read);
    free(p.notes);
    free(p.bars);
    free(spare);
    free_score(&p.s);
    free(text.data);
    return result;
}

/* ------------------------------------------------------------------ byte pair encoding */
/* The same algorithm as tokenizers/trained.py. A text is an array of tokens where -1 separates the pieces, and
 * marks says which tokens start a word (1), or are a word on their own (2). The pairs never cross two words. */
enum { STARTS = 1, ALONE = 2 };

typedef struct {
    int32_t a, b, merged;  /* the token that it makes, or -1 */
    int32_t head, tail;  /* the positions of its first tokens */
    int64_t count, touched;
} Pair;

typedef struct {
    int64_t count;
    int32_t a, b, pair;
} Candidate;

typedef struct {
    size_t start, size;
} Content;

typedef struct {
    int32_t *symbols, *next, *prev;  /* next and prev are -1 at the ends of each word */
    int32_t *pair_at, *later, *earlier;  /* the pair that starts in each position, and its list */
    Pair *pairs;
    size_t n_pairs, cap_pairs;
    int32_t *slots;  /* a hash table of pairs */
    size_t n_slots;
    Candidate *heap;
    size_t n_heap, cap_heap;
    int32_t *touched;
    size_t n_touched, cap_touched;
    int32_t *pool;  /* the first tokens that each token is made of */
    size_t n_pool, cap_pool;
    Content *contents;
    size_t n_contents, cap_contents;
    int32_t *names;  /* a hash table of contents */
    size_t n_names;
    int32_t *places;
    size_t cap_places;
    int64_t step;
} Trainer;

static inline uint64_t mix(uint64_t x)
{
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9u;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebu;
    return x ^ (x >> 31);
}

static inline uint64_t hash_pair(int32_t a, int32_t b)
{
    return mix((uint64_t)(uint32_t)a << 32 | (uint32_t)b);
}

static int64_t find_pair(Trainer *t, int32_t a, int32_t b)
{
    if (2 * (t->n_pairs + 1) > t->n_slots) {
        size_t size = t->n_slots ? 2 * t->n_slots : 1024;
        int32_t *slots = malloc(size * sizeof *slots);
        if (!slots)
            return -1;
        memset(slots, -1, size * sizeof *slots);
        for (size_t i = 0; i < t->n_pairs; i++) {
            size_t slot = hash_pair(t->pairs[i].a, t->pairs[i].b) & (size - 1);
            while (slots[slot] >= 0)
                slot = (slot + 1) & (size - 1);
            slots[slot] = (int32_t)i;
        }
        free(t->slots);
        t->slots = slots;
        t->n_slots = size;
    }
    size_t slot = hash_pair(a, b) & (t->n_slots - 1);
    for (; t->slots[slot] >= 0; slot = (slot + 1) & (t->n_slots - 1))
        if (t->pairs[t->slots[slot]].a == a && t->pairs[t->slots[slot]].b == b)
            return t->slots[slot];
    if (t->n_pairs >= INT32_MAX)
        return -1;
    Pair *pair = PUSH(t, pairs, n_pairs, cap_pairs);
    if (!pair)
        return -1;
    *pair = (Pair){a, b, -1, -1, -1, 0, -1};
    return t->slots[slot] = (int32_t)(t->n_pairs - 1);
}

/* The pair that starts in a position */
static int add_pair(Trainer *t, int32_t at)
{
    int64_t found = find_pair(t, t->symbols[at], t->symbols[t->next[at]]);
    if (found < 0)
        return 0;
    Pair *pair = &t->pairs[found];
    if (pair->touched != t->step) {
        int32_t *touched = PUSH(t, touched, n_touched, cap_touched);
        if (!touched)
            return 0;
        *touched = (int32_t)found;
        pair->touched = t->step;
    }
    pair->count++;
    t->pair_at[at] = (int32_t)found;
    t->later[at] = -1;
    t->earlier[at] = pair->tail;
    if (pair->tail >= 0)
        t->later[pair->tail] = at;
    else
        pair->head = at;
    pair->tail = at;
    return 1;
}

static void remove_pair(Trainer *t, int32_t at)
{
    Pair *pair = &t->pairs[t->pair_at[at]];
    int32_t later = t->later[at], earlier = t->earlier[at];
    pair->count--;
    if (earlier >= 0)
        t->later[earlier] = later;
    else
        pair->head = later;
    if (later >= 0)
        t->earlier[later] = earlier;
    else
        pair->tail = earlier;
}

/* The most frequent pair goes first, and then the one with the lowest tokens */
static inline int goes_before(const Candidate *x, const Candidate *y)
{
    if (x->count != y->count)
        return x->count > y->count;
    return x->a != y->a ? x->a < y->a : x->b < y->b;
}

static int push_candidate(Trainer *t, int32_t index)
{
    const Pair *pair = &t->pairs[index];
    Candidate new = {pair->count, pair->a, pair->b, index};
    if (!grow((void **)&t->heap, &t->cap_heap, t->n_heap + 1, sizeof *t->heap))
        return 0;
    size_t i = t->n_heap++;
    for (; i && goes_before(&new, &t->heap[(i - 1) / 2]); i = (i - 1) / 2)
        t->heap[i] = t->heap[(i - 1) / 2];
    t->heap[i] = new;
    return 1;
}

static Candidate pop_candidate(Trainer *t)
{
    Candidate first = t->heap[0], last = t->heap[--t->n_heap];
    size_t i = 0;
    for (;;) {
        size_t child = 2 * i + 1;
        if (child >= t->n_heap)
            break;
        if (child + 1 < t->n_heap && goes_before(&t->heap[child + 1], &t->heap[child]))
            child++;
        if (!goes_before(&t->heap[child], &last))
            break;
        t->heap[i] = t->heap[child];
        i = child;
    }
    t->heap[i] = last;
    return first;
}

/* The pairs that have more places than before */
static int push_touched(Trainer *t, int64_t min_count)
{
    for (size_t i = 0; i < t->n_touched; i++)
        if (t->pairs[t->touched[i]].count >= min_count && !push_candidate(t, t->touched[i]))
            return 0;
    t->n_touched = 0;
    t->step++;
    return 1;
}

/* The token with the content of two others. It can already exist: (a b) c is the same as a (b c). */
static int64_t join(Trainer *t, int32_t a, int32_t b)
{
    if (2 * (t->n_contents + 1) > t->n_names) {
        size_t size = 1024;  /* the first time there can already be many tokens */
        while (size < 4 * (t->n_contents + 1))
            size *= 2;
        int32_t *names = malloc(size * sizeof *names);
        if (!names)
            return -1;
        memset(names, -1, size * sizeof *names);
        for (size_t i = 0; i < t->n_contents; i++) {
            uint64_t hash = 0;
            for (size_t j = 0; j < t->contents[i].size; j++)
                hash = mix(hash + (uint64_t)t->pool[t->contents[i].start + j] + 1);
            size_t slot = hash & (size - 1);
            while (names[slot] >= 0)
                slot = (slot + 1) & (size - 1);
            names[slot] = (int32_t)i;
        }
        free(t->names);
        t->names = names;
        t->n_names = size;
    }
    Content x = t->contents[a], y = t->contents[b];
    size_t size = x.size + y.size;
    uint64_t hash = 0;
    if (!grow((void **)&t->pool, &t->cap_pool, t->n_pool + size, sizeof *t->pool))
        return -1;
    int32_t *content = t->pool + t->n_pool;
    memcpy(content, t->pool + x.start, x.size * sizeof *content);
    memcpy(content + x.size, t->pool + y.start, y.size * sizeof *content);
    for (size_t j = 0; j < size; j++)
        hash = mix(hash + (uint64_t)content[j] + 1);
    size_t slot = hash & (t->n_names - 1);
    for (; t->names[slot] >= 0; slot = (slot + 1) & (t->n_names - 1)) {
        Content other = t->contents[t->names[slot]];
        if (other.size == size && !memcmp(t->pool + other.start, content, size * sizeof *content))
            return t->names[slot];
    }
    Content *new = PUSH(t, contents, n_contents, cap_contents);
    if (!new)
        return -1;
    *new = (Content){t->n_pool, size};
    t->n_pool += size;
    return t->names[slot] = (int32_t)(t->n_contents - 1);
}

static int merge_at(Trainer *t, int32_t i, int32_t new)
{
    int32_t j = t->next[i], before = t->prev[i], after = t->next[j];
    remove_pair(t, i);
    if (before >= 0)
        remove_pair(t, before);
    if (after >= 0)
        remove_pair(t, j);
    t->symbols[i] = new;
    t->symbols[j] = -1;
    t->next[i] = after;
    if (after >= 0)
        t->prev[after] = i;
    return (before < 0 || add_pair(t, before)) && (after < 0 || add_pair(t, i));
}

static int compare_places(const void *a, const void *b)
{
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

/* From left to right, which matters when a token is repeated: a a a is (a a) a */
static int merge_everywhere(Trainer *t, int32_t index, int32_t new)
{
    int32_t a = t->pairs[index].a, b = t->pairs[index].b;
    if (a != b) {
        /* t->pairs can move */
        while (t->pairs[index].head >= 0)
            if (!merge_at(t, t->pairs[index].head, new))
                return 0;
        return 1;
    }
    size_t n = 0;
    if (!grow((void **)&t->places, &t->cap_places, (size_t)t->pairs[index].count, sizeof *t->places))
        return 0;
    for (int32_t at = t->pairs[index].head; at >= 0; at = t->later[at])
        t->places[n++] = at;
    qsort(t->places, n, sizeof *t->places, compare_places);
    for (size_t i = 0; i < n; i++) {
        int32_t at = t->places[i];
        if (t->symbols[at] == a && t->next[at] >= 0 && t->symbols[t->next[at]] == b && !merge_at(t, at, new))
            return 0;
    }
    return 1;
}

/* The neighbours of each token in its word */
static void split_words(const int32_t *text, size_t n, const char *marks, int32_t *next, int32_t *prev)
{
    for (size_t i = 0; i < n; i++) {
        int joined = i && text[i] >= 0 && text[i - 1] >= 0 && !marks[text[i]] && marks[text[i - 1]] != ALONE;
        next[i] = -1;
        prev[i] = joined ? (int32_t)i - 1 : -1;
        if (joined)
            next[i - 1] = (int32_t)i;
    }
}

/* Writes a, b and the new token of each merge. 0 without memory. */
static int learn(Trainer *t, const int32_t *text, size_t n, const char *marks, size_t n_marks, size_t vocab_size,
                 int64_t min_count, Text *merges)
{
    size_t bytes = (n + 1) * sizeof(int32_t);
    t->symbols = malloc(bytes);
    t->next = malloc(bytes);
    t->prev = malloc(bytes);
    t->pair_at = malloc(bytes);
    t->later = malloc(bytes);
    t->earlier = malloc(bytes);
    if (!t->symbols || !t->next || !t->prev || !t->pair_at || !t->later || !t->earlier)
        return 0;
    memcpy(t->symbols, text, n * sizeof *text);
    split_words(text, n, marks, t->next, t->prev);
    for (size_t i = 0; i < n_marks; i++) {
        int32_t *token = PUSH(t, pool, n_pool, cap_pool);
        Content *content = PUSH(t, contents, n_contents, cap_contents);
        if (!token || !content)
            return 0;
        *token = (int32_t)i;
        *content = (Content){i, 1};
    }
    for (size_t i = 0; i < n; i++)
        if (t->next[i] >= 0 && !add_pair(t, (int32_t)i))
            return 0;
    if (!push_touched(t, min_count))
        return 0;
    while (t->n_contents < vocab_size && t->n_heap) {
        Candidate best = pop_candidate(t);
        Pair *pair = &t->pairs[best.pair];
        if (pair->count != best.count) {
            /* if it has more places now, it is also in another place of the heap */
            if (pair->count < best.count && pair->count >= min_count && !push_candidate(t, best.pair))
                return 0;
            continue;
        }
        int64_t new = join(t, best.a, best.b);
        if (new < 0)
            return 0;
        if (pair->merged < 0) {
            int32_t merge[3] = {best.a, best.b, (int32_t)new};
            pair->merged = (int32_t)new;
            if (!room(merges, sizeof merge))
                return 0;
            put_text(merges, (const char *)merge, sizeof merge);
        }
        if (!merge_everywhere(t, best.pair, (int32_t)new) || !push_touched(t, min_count))
            return 0;
    }
    return 1;
}

/* The tokens of the text have to be in the vocabulary */
static int is_text(const int32_t *text, Py_ssize_t bytes, Py_ssize_t n_marks)
{
    int valid = bytes % (Py_ssize_t)sizeof *text == 0 && bytes / (Py_ssize_t)sizeof *text < INT32_MAX && n_marks < INT32_MAX;
    for (Py_ssize_t i = 0; valid && i < bytes / (Py_ssize_t)sizeof *text; i++)
        valid = text[i] >= -1 && text[i] < n_marks;
    if (!valid)
        PyErr_SetString(PyExc_ValueError, "The tokens are not valid.");
    return valid;
}

PyDoc_STRVAR(learn_merges_doc,
"learn_merges(text, marks, vocab_size, min_count)\n--\n\n"
"The merges of byte pair encoding, as groups of 3 int32: two tokens and the one that they make.");

static PyObject *learn_merges(PyObject *self, PyObject *args)
{
    const char *data, *marks;
    Py_ssize_t bytes, n_marks, vocab_size;
    long long min_count;
    int worked;
    (void)self;
    if (!PyArg_ParseTuple(args, "y#y#nL", &data, &bytes, &marks, &n_marks, &vocab_size, &min_count))
        return NULL;
    const int32_t *text = (const int32_t *)data;
    if (!is_text(text, bytes, n_marks))
        return NULL;
    if (vocab_size >= INT32_MAX || min_count < 1) {
        PyErr_SetString(PyExc_ValueError, "The size of the vocabulary or the frequency are not valid.");
        return NULL;
    }
    Trainer t = {0};
    Text merges = {0};
    PyObject *result = NULL;
    Py_BEGIN_ALLOW_THREADS
    worked = learn(&t, text, (size_t)bytes / sizeof *text, marks, (size_t)n_marks, vocab_size < 0 ? 0 : (size_t)vocab_size,
                   min_count, &merges);
    Py_END_ALLOW_THREADS
    if (worked)
        result = PyBytes_FromStringAndSize(merges.data ? merges.data : "", (Py_ssize_t)merges.size);
    else
        PyErr_NoMemory();
    free(t.symbols);
    free(t.next);
    free(t.prev);
    free(t.pair_at);
    free(t.later);
    free(t.earlier);
    free(t.pairs);
    free(t.slots);
    free(t.heap);
    free(t.touched);
    free(t.pool);
    free(t.contents);
    free(t.names);
    free(t.places);
    free(merges.data);
    return result;
}

/* A hash table with the merges */
typedef struct {
    int32_t a, b, new, rank;
} Merge;

typedef struct {
    size_t size;
    Merge slots[];
} Merges;

static void free_merges(PyObject *capsule)
{
    free(PyCapsule_GetPointer(capsule, "musicaiz._fast.merges"));
}

PyDoc_STRVAR(prepare_merges_doc, "prepare_merges(merges)\n--\n\nThe result of learn_merges, ready for apply_merges.");

static PyObject *prepare_merges(PyObject *self, PyObject *args)
{
    const char *data;
    Py_ssize_t bytes;
    (void)self;
    if (!PyArg_ParseTuple(args, "y#", &data, &bytes))
        return NULL;
    size_t n = (size_t)bytes / (3 * sizeof(int32_t)), size = 16;
    while (size < 2 * n)
        size *= 2;
    if (n >= INT32_MAX) {
        PyErr_SetString(PyExc_ValueError, "There are too many merges.");
        return NULL;
    }
    Merges *merges = malloc(sizeof *merges + size * sizeof *merges->slots);
    if (!merges)
        return PyErr_NoMemory();
    merges->size = size;
    for (size_t i = 0; i < size; i++)
        merges->slots[i].rank = -1;
    for (size_t i = 0; i < n; i++) {
        int32_t merge[3];
        memcpy(merge, data + i * sizeof merge, sizeof merge);
        size_t slot = hash_pair(merge[0], merge[1]) & (size - 1);
        while (merges->slots[slot].rank >= 0)
            slot = (slot + 1) & (size - 1);
        merges->slots[slot] = (Merge){merge[0], merge[1], merge[2], (int32_t)i};
    }
    PyObject *capsule = PyCapsule_New(merges, "musicaiz._fast.merges", free_merges);
    if (!capsule)
        free(merges);
    return capsule;
}

static inline const Merge *find_merge(const Merges *merges, int32_t a, int32_t b)
{
    size_t slot = hash_pair(a, b) & (merges->size - 1);
    for (; merges->slots[slot].rank >= 0; slot = (slot + 1) & (merges->size - 1))
        if (merges->slots[slot].a == a && merges->slots[slot].b == b)
            return &merges->slots[slot];
    return NULL;
}

/* The merges that can be done, by their rank and then from left to right, in one number */
typedef struct {
    uint64_t *data;
    size_t size, capacity;
} Queue;

static int push_merge(Queue *q, const Merges *merges, const int32_t *symbols, const int32_t *next, int32_t at)
{
    const Merge *merge = find_merge(merges, symbols[at], symbols[next[at]]);
    if (!merge)
        return 1;
    uint64_t new = (uint64_t)merge->rank << 32 | (uint32_t)at;
    if (!grow((void **)&q->data, &q->capacity, q->size + 1, sizeof *q->data))
        return 0;
    size_t i = q->size++;
    for (; i && new < q->data[(i - 1) / 2]; i = (i - 1) / 2)
        q->data[i] = q->data[(i - 1) / 2];
    q->data[i] = new;
    return 1;
}

static uint64_t pop_merge(Queue *q)
{
    uint64_t first = q->data[0], last = q->data[--q->size];
    size_t i = 0;
    for (;;) {
        size_t child = 2 * i + 1;
        if (child >= q->size)
            break;
        if (child + 1 < q->size && q->data[child + 1] < q->data[child])
            child++;
        if (last <= q->data[child])
            break;
        q->data[i] = q->data[child];
        i = child;
    }
    q->data[i] = last;
    return first;
}

static int apply(const Merges *merges, int32_t *symbols, int32_t *next, int32_t *prev, size_t n, Queue *q)
{
    for (size_t start = 0, end; start < n; start = end) {
        for (end = start; next[end] >= 0; end++)
            if (!push_merge(q, merges, symbols, next, (int32_t)end))
                return 0;
        end++;
        while (q->size) {
            uint64_t best = pop_merge(q);
            int32_t i = (int32_t)(best & 0xFFFFFFFFu), j = next[i];
            if (symbols[i] < 0 || j < 0)
                continue;
            const Merge *merge = find_merge(merges, symbols[i], symbols[j]);
            if (!merge || (uint64_t)merge->rank != best >> 32)
                continue;  /* one of its tokens is in another merge */
            symbols[i] = merge->new;
            symbols[j] = -1;
            next[i] = next[j];
            if (next[i] >= 0)
                prev[next[i]] = i;
            if ((prev[i] >= 0 && !push_merge(q, merges, symbols, next, prev[i])) ||
                (next[i] >= 0 && !push_merge(q, merges, symbols, next, i)))
                return 0;
        }
    }
    return 1;
}

PyDoc_STRVAR(apply_merges_doc,
"apply_merges(text, marks, merges)\n--\n\nThe text with the merges done, as int32, without the separators.");

static PyObject *apply_merges(PyObject *self, PyObject *args)
{
    const char *data, *marks;
    Py_ssize_t bytes, n_marks;
    PyObject *capsule, *result = NULL;
    int worked;
    (void)self;
    if (!PyArg_ParseTuple(args, "y#y#O", &data, &bytes, &marks, &n_marks, &capsule))
        return NULL;
    const Merges *merges = PyCapsule_GetPointer(capsule, "musicaiz._fast.merges");
    if (!merges || !is_text((const int32_t *)data, bytes, n_marks))
        return NULL;
    size_t n = (size_t)bytes / sizeof(int32_t), left = 0;
    int32_t *symbols = malloc(3 * (n + 1) * sizeof *symbols);
    Queue q = {0};
    if (!symbols)
        return PyErr_NoMemory();
    int32_t *next = symbols + n + 1, *prev = next + n + 1;
    Py_BEGIN_ALLOW_THREADS
    memcpy(symbols, data, n * sizeof *symbols);
    split_words(symbols, n, marks, next, prev);
    worked = apply(merges, symbols, next, prev, n, &q);
    for (size_t i = 0; worked && i < n; i++)
        if (symbols[i] >= 0)
            symbols[left++] = symbols[i];
    Py_END_ALLOW_THREADS
    if (worked)
        result = PyBytes_FromStringAndSize((const char *)symbols, (Py_ssize_t)(left * sizeof *symbols));
    else
        PyErr_NoMemory();
    free(symbols);
    free(q.data);
    return result;
}

static PyMethodDef methods[] = {
    {"parse_midi", parse_midi, METH_VARARGS, parse_midi_doc},
    {"tokenize", tokenize, METH_VARARGS, tokenize_doc},
    {"learn_merges", learn_merges, METH_VARARGS, learn_merges_doc},
    {"prepare_merges", prepare_merges, METH_VARARGS, prepare_merges_doc},
    {"apply_merges", apply_merges, METH_VARARGS, apply_merges_doc},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_fast", "The slow loops of musicaiz in C.", -1, methods, NULL, NULL, NULL, NULL,
};

PyMODINIT_FUNC PyInit__fast(void)
{
    return PyModule_Create(&module);
}

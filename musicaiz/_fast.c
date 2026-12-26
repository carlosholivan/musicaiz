/* The slow loops of musicaiz in C: reading MIDI files and writing REMI tokens.
 *
 * It is optional. Everything here has a version in Python that gives the same result
 * (io/midi.py and tokenizers/remi.py), and the tests compare both.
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

/* ------------------------------------------------------------------ REMI tokens */
typedef struct {
    char *data;
    size_t size, capacity;
} Text;

static void put(Text *text, const char *key, size_t length, int64_t value)
{
    char digits[24];
    int n = 0;
    uint64_t rest = value < 0 ? (uint64_t)-value : (uint64_t)value;
    memcpy(text->data + text->size, key, length);
    text->size += length;
    if (value < 0)
        text->data[text->size++] = '-';
    do
        digits[n++] = (char)('0' + rest % 10);
    while (rest /= 10);
    while (n)
        text->data[text->size++] = digits[--n];
}

#define PUT(text, key, value) put(text, key, sizeof key - 1, value)

typedef struct {
    Note *notes;
    size_t n_notes;
    Tempo *tempos;
    size_t n_tempos;
    Event *meters, *lengths;
    size_t n_meters, n_lengths;
    int resolution, per_whole, ticks_sub_beat, velocity;
    const char *programs;  /* 128 marks, or NULL for all of them */
} Remi;

/* The start of a note moved to the closest subdivision of its bar */
static int64_t snap(int64_t tick, int64_t start, int64_t end, double step)
{
    int64_t near = (int64_t)((double)(tick - start) / step), best = start, distance = INT64_MAX;
    for (int64_t k = near > 0 ? near - 1 : 0; k <= near + 2; k++) {
        int64_t line = start + (int64_t)nearbyint((double)k * step);
        if (line >= end)
            break;
        int64_t d = line > tick ? line - tick : tick - line;
        if (d < distance) {
            distance = d;
            best = line;
        }
    }
    return best;
}

static int64_t length_of(const Remi *r, int64_t ticks)
{
    int64_t best = 0, distance = INT64_MAX;
    for (size_t i = 0; i < r->n_lengths; i++) {
        int64_t d = llabs(r->lengths[i].tick - ticks);
        if (d < distance) {
            distance = d;
            best = r->lengths[i].a;
        }
    }
    return best;
}

/* 1 if it worked, 0 without memory and -1 if a bar has no length, which Python has to report */
static int write_remi(const Remi *r, Text *text)
{
    int64_t end = 0;
    size_t i = 0, tempo = 0;
    int program = -1;
    double bpm = -1;
    double step = r->per_whole ? 4.0 * r->resolution / r->per_whole : 0;
    for (size_t n = 0; n < r->n_notes; n++)
        if (r->notes[n].end > end)
            end = r->notes[n].end;
    int64_t bar = 0;
    for (size_t m = 0; m < r->n_meters && i < r->n_notes; m++) {
        const Event *meter = &r->meters[m];
        double length = (double)((int64_t)meter->a * 4 * r->resolution) / meter->b;
        int last = m + 1 == r->n_meters;
        int64_t limit = last || r->meters[m + 1].tick > end ? end : r->meters[m + 1].tick;
        for (int64_t k = 0;; k++, bar++) {
            int64_t start = meter->tick + (int64_t)nearbyint((double)k * length);
            if (start >= limit)
                break;
            int64_t stop = meter->tick + (int64_t)nearbyint((double)(k + 1) * length);
            if (!last && stop > r->meters[m + 1].tick)
                stop = r->meters[m + 1].tick;
            if (stop <= start)
                return -1;
            int64_t position = -1;
            int written = 0;
            for (; i < r->n_notes && r->notes[i].start < stop; i++) {
                const Note *note = &r->notes[i];
                if (r->programs && !r->programs[note->program])
                    continue;
                if (!grow((void **)&text->data, &text->capacity, text->size + 256, 1))
                    return 0;
                if (!written) {
                    PUT(text, "BAR=", bar);
                    PUT(text, " TIME_SIG=", meter->a);
                    PUT(text, "/", meter->b);
                    written = 1;
                }
                int64_t at = step > 0 ? snap(note->start, start, stop, step) : note->start;
                int64_t sub_beat = (int64_t)((double)(at - start) / r->ticks_sub_beat);
                if (sub_beat != position) {
                    while (tempo + 1 < r->n_tempos && r->tempos[tempo + 1].tick <= note->start)
                        tempo++;
                    PUT(text, " SUB_BEAT=", sub_beat);
                    if (r->tempos[tempo].bpm != bpm)
                        PUT(text, " TEMPO=", (int64_t)r->tempos[tempo].bpm);
                    bpm = r->tempos[tempo].bpm;
                    position = sub_beat;
                }
                if (note->program != program)
                    PUT(text, " INST=", note->program);
                program = note->program;
                PUT(text, " PITCH=", note->pitch);
                PUT(text, " DUR=", length_of(r, note->end - note->start));
                if (r->velocity)
                    PUT(text, " VELOCITY=", note->velocity);
            }
            if (written)
                text->data[text->size++] = ' ';
        }
    }
    return 1;
}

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

PyDoc_STRVAR(remi_doc,
"remi(rows, resolution, tempos, meters, lengths, per_whole, ticks_sub_beat, programs, velocity)\n--\n\n"
"The REMI tokens of the rows of parse_midi, or None if only the version in Python can say what is wrong.");

static PyObject *remi(PyObject *self, PyObject *args)
{
    PyObject *rows, *tempos, *meters, *lengths, *result = NULL;
    Py_ssize_t n_programs = 0;
    Remi r = {0};
    Text text = {0};
    Score s = {0};
    int done = 0;
    (void)self;
    if (!PyArg_ParseTuple(args, "O!iO!O!O!iiz#p", &PyByteArray_Type, &rows, &r.resolution, &PyList_Type, &tempos,
                          &PyList_Type, &meters, &PyList_Type, &lengths, &r.per_whole, &r.ticks_sub_beat,
                          &r.programs, &n_programs, &r.velocity))
        return NULL;
    if ((r.programs && n_programs != 128) || r.ticks_sub_beat <= 0 || r.per_whole < 0 || r.resolution <= 0) {
        PyErr_SetString(PyExc_ValueError, "The arguments of the tokenizer are not valid.");
        return NULL;
    }
    r.meters = read_events(meters, &r.n_meters);
    r.lengths = r.meters ? read_events(lengths, &r.n_lengths) : NULL;
    if (!r.lengths)
        goto end;
    s.resolution = r.resolution;
    s.n_tempos = (size_t)PyList_Size(tempos);
    s.tempos = calloc(s.n_tempos + 1, sizeof *s.tempos);
    r.n_notes = (size_t)(PyByteArray_Size(rows) / ROW);
    r.notes = malloc((r.n_notes + 1) * sizeof *r.notes);
    Note *spare = malloc((r.n_notes + 1) * sizeof *spare);
    if (!s.tempos || !r.notes || !spare) {
        free(spare);
        PyErr_NoMemory();
        goto end;
    }
    for (size_t i = 0; i < s.n_tempos; i++) {
        long long tick;
        if (!PyArg_ParseTuple(PyList_GetItem(tempos, (Py_ssize_t)i), "Ld", &tick, &s.tempos[i].bpm)) {
            free(spare);
            goto end;
        }
        s.tempos[i].tick = tick;
    }
    if (place_tempos(&s)) {
        free(spare);
        PyErr_NoMemory();
        goto end;
    }
    r.tempos = s.tempos;
    r.n_tempos = s.n_tempos;
    const char *row = PyByteArray_AsString(rows);
    for (size_t i = 0; i < r.n_notes; i++, row += ROW) {
        int16_t pitch, velocity, program;
        memcpy(&r.notes[i].start, row + START, 8);
        memcpy(&r.notes[i].end, row + END, 8);
        memcpy(&pitch, row + PITCH, 2);
        memcpy(&velocity, row + VELOCITY, 2);
        memcpy(&program, row + PROGRAM, 2);
        r.notes[i].pitch = (uint8_t)pitch;
        r.notes[i].velocity = (uint8_t)velocity;
        r.notes[i].program = (uint8_t)(program & 0x7F);
    }
    Py_BEGIN_ALLOW_THREADS
    merge_sort(r.notes, spare, r.n_notes, 0);
    done = write_remi(&r, &text);
    Py_END_ALLOW_THREADS
    free(spare);
    if (done > 0) {
        if (text.size)
            text.size--;  /* the last space */
        result = PyUnicode_DecodeASCII(text.data ? text.data : "", (Py_ssize_t)text.size, NULL);
    } else if (done < 0) {
        result = Py_None;
        Py_INCREF(result);
    } else
        PyErr_NoMemory();

end:
    free(r.meters);
    free(r.lengths);
    free_score(&s);
    free(r.notes);
    free(text.data);
    return result;
}

static PyMethodDef methods[] = {
    {"parse_midi", parse_midi, METH_VARARGS, parse_midi_doc},
    {"remi", remi, METH_VARARGS, remi_doc},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_fast", "The slow loops of musicaiz in C.", -1, methods, NULL, NULL, NULL, NULL,
};

PyMODINIT_FUNC PyInit__fast(void)
{
    return PyModule_Create(&module);
}

package pix

import (
	"image"
	"testing"
)

func TestBufferOverlap(t *testing.T) {
	d := DenseDims(8, 6, ShapeRGBA8888)
	a, err := MakeBuffer(d, make([]byte, d.Size()))
	if err != nil {
		t.Fatal(err)
	}
	b, _ := MakeBuffer(d, make([]byte, d.Size()))
	sub := func(r image.Rectangle) Buffer {
		v, err := a.Sub(r)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	left, right := sub(image.Rect(0, 0, 4, 6)), sub(image.Rect(4, 0, 8, 6))
	top, bottom := sub(image.Rect(0, 0, 8, 3)), sub(image.Rect(0, 3, 8, 6))
	full := sub(image.Rect(0, 0, 8, 6))
	lab := a
	lab.dims.Shape = ShapeLabA8888
	gray, _ := MakeBuffer(Dims{Width: 8, Height: 6, Stride: d.Stride, Shape: ShapeGray8}, a.data)
	for _, c := range []struct {
		name          string
		x, y          *Buffer
		overlap, same bool
	}{
		{"separate", &a, &b, false, false},
		{"itself", &a, &a, true, true},
		{"full view", &a, &full, true, true},
		{"top and bottom halves", &top, &bottom, false, false},
		{"left and right halves interleave", &left, &right, true, false},
		{"view and parent", &left, &a, true, false},
		{"rgba and laba", &a, &lab, true, true},
		{"rgba and gray", &a, &gray, true, false},
		{"empty", &a, &Buffer{}, false, false},
	} {
		if got := c.x.Overlaps(c.y); got != c.overlap || c.y.Overlaps(c.x) != got {
			t.Errorf("%s: Overlaps %v, want %v", c.name, got, c.overlap)
		}
		if got := c.x.SameMemory(c.y); got != c.same || c.y.SameMemory(c.x) != got {
			t.Errorf("%s: SameMemory %v, want %v", c.name, got, c.same)
		}
	}
}

func TestNV12(t *testing.T) {
	d := DenseDims(6, 4, ShapeNV12)
	if want := (Dims{Width: 6, Height: 4, Stride: 6, Shape: ShapeNV12}); d != want || d.Size() != 36 || d.Rows() != 6 || d.SizeRow() != 6 {
		t.Fatalf("%+v of %d bytes in %d rows of %d", d, d.Size(), d.Rows(), d.SizeRow())
	}
	d.Stride = 8
	data := make([]byte, d.Size())
	for i := range data {
		data[i] = byte(i)
	}
	if len(data) != 5*8+6 {
		t.Fatalf("%d bytes", len(data))
	}
	b, err := MakeBuffer(d, data)
	if err != nil {
		t.Fatal(err)
	}
	if luma, chroma := b.Row(3), b.Row(d.Height+1); luma[0] != 24 || chroma[0] != 40 || len(chroma) != 6 {
		t.Errorf("rows %v and %v", luma, chroma)
	}
	if _, err := MakeBuffer(d, data[:len(data)-1]); err == nil {
		t.Error("made of too few bytes")
	}
	if _, err := b.Sub(image.Rect(0, 0, 2, 2)); err == nil {
		t.Error("a view of two planes")
	}
	// Pixels of as many bits that are laid out otherwise.
	o, err := MakeBuffer(Dims{Width: 4, Height: 4, Stride: 8, Shape: ShapeRGB444BE}, data)
	if err != nil {
		t.Fatal(err)
	}
	p, err := MakeBuffer(Dims{Width: 4, Height: 4, Stride: 8, Shape: ShapeNV12}, data)
	if err != nil {
		t.Fatal(err)
	}
	if p.SameMemory(&o) || !p.SameMemory(&p) {
		t.Error("the same memory as rgb444, or not as itself")
	}
	for _, d := range []Dims{{Width: 5, Height: 4, Stride: 8, Shape: ShapeNV12}, {Width: 6, Height: 3, Stride: 8, Shape: ShapeNV12}, {Width: 6, Height: 4, Stride: 5, Shape: ShapeNV12}} {
		if d.Validate() == nil {
			t.Errorf("%+v is valid", d)
		}
	}
}

// Draw the local SwiftUI app's waveform icon at each macOS icon resolution.
import AppKit

let directory = URL(fileURLWithPath: CommandLine.arguments[1])
for size in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let pixels = size * scale
        let image = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
                                      bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                      colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: image)
        let factor = CGFloat(pixels) / 1024
        NSGraphicsContext.current!.cgContext.scaleBy(x: factor, y: factor)
        let tile = NSBezierPath(roundedRect: NSRect(x: 96, y: 96, width: 832, height: 832), xRadius: 188, yRadius: 188)
        NSGradient(starting: NSColor(srgbRed: 0.13, green: 0.78, blue: 0.76, alpha: 1),
                   ending: NSColor(srgbRed: 0.30, green: 0.20, blue: 0.76, alpha: 1))!.draw(in: tile, angle: -55)
        NSColor.white.setFill()
        for (index, height) in [122, 282, 470, 212, 368, 262, 112].enumerated() {
            let rect = NSRect(x: 237 + 82 * index, y: 512 - height / 2, width: 58, height: height)
            NSBezierPath(roundedRect: rect, xRadius: 29, yRadius: 29).fill()
        }
        NSGraphicsContext.restoreGraphicsState()
        let suffix = scale == 2 ? "@2x" : ""
        try image.representation(using: .png, properties: [:])!.write(to:
            directory.appendingPathComponent("icon_\(size)x\(size)\(suffix).png"))
    }
}

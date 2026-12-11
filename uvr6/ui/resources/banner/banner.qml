import QtQuick

// The banner drawn by the graphics card (uvr6/ui/widgets/banner_gpu.py). Three layers, in the
// order of BannerWidget.paintEvent: the field and the dots (a picture Python paints when something changes), the
// five lines (a shader on Qt Quick's render thread), and the light masthead's foot, the logo and the sun and moon
// switch (a second picture). The lines need no Python and no GUI thread while they move, so a busy application
// cannot make them stutter. A theme change lays the old look over the new one and fades it out.
Item {
    id: root

    property bool go: false
    property url underSource: ""
    property url overSource: ""
    property url coverSource: ""
    property int coverFadeMs: 0
    property int coverSerial: 0

    property real anchorT: 0
    property real anchorC: 0
    property real speedFrom: 0
    property real speedTo: 0
    property real speedEase: 0.5
    property real riseT: 0
    property real riseFrom: 1
    property real riseTo: 1
    property real riseEase: 0.9
    property real waveLeft: 0
    property real waveWidth: width
    property real waveAlpha: 0.95
    property real logoLeft: 0
    property real logoRight: 0
    property real floorY: height
    property real logoOn: 0
    property color colorA: "#2fb8c4"
    property color colorB: "#4f6fe0"

    Image {
        anchors.fill: parent
        source: root.underSource
        smooth: false
        cache: false
        asynchronous: false
    }

    ShaderEffect {
        id: fx
        anchors.fill: parent
        property real time: 0
        property real anchorT: root.anchorT
        property real anchorC: root.anchorC
        property real speedFrom: root.speedFrom
        property real speedTo: root.speedTo
        property real speedEase: root.speedEase
        property real riseT: root.riseT
        property real riseFrom: root.riseFrom
        property real riseTo: root.riseTo
        property real riseEase: root.riseEase
        property real wpx: width
        property real hpx: height
        property real dpr: Screen.devicePixelRatio
        property real waveLeft: root.waveLeft
        property real waveWidth: root.waveWidth
        property real waveAlpha: root.waveAlpha
        property real logoLeft: root.logoLeft
        property real logoRight: root.logoRight
        property real floorY: root.floorY
        property real logoOn: root.logoOn
        property color colorA: root.colorA
        property color colorB: root.colorB
        fragmentShader: "banner_lines.frag.qsb"

        UniformAnimator {
            // one second a second, never stopped: started in the event loop's turn after the window shows
            target: fx
            uniform: "time"
            from: 0
            to: 3600
            duration: 3600000
            loops: Animation.Infinite
            running: root.go
        }
    }

    Image {
        anchors.fill: parent
        source: root.overSource
        smooth: false
        cache: false
        asynchronous: false
    }

    Image {
        // the old look during a theme change, fading out over the new one
        id: cover
        anchors.fill: parent
        source: root.coverSource
        smooth: false
        cache: false
        asynchronous: false
        opacity: 0
        visible: opacity > 0
    }

    NumberAnimation {
        id: coverFade
        target: cover
        property: "opacity"
        to: 0
        easing.type: Easing.InOutQuad
    }

    // a new serial: the cover shows at once; with a duration it then fades out over it, without one it stays
    onCoverSerialChanged: {
        coverFade.stop()
        cover.opacity = root.coverSource == "" ? 0 : 1
        if (root.coverFadeMs > 0 && root.coverSource != "") {
            coverFade.duration = root.coverFadeMs
            coverFade.from = 1
            coverFade.start()
        }
    }
}

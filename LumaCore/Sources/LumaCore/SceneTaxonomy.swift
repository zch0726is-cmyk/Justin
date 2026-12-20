import Foundation

/// Scene classes used by the whole app. The trained Core ML model
/// (training/scene) outputs exactly these identifiers, in this order.
public enum SceneKind: String, CaseIterable, Codable, Sendable {
    case portrait          // one person is the subject
    case group             // two or more people are the subject
    case food
    case architecture      // buildings, skyline, interiors with strong lines
    case street            // street, alley, people as small elements
    case nightCity         // night street / neon / city lights
    case mountain
    case coast             // sea, beach, coastline
    case lakeReflection    // still water, mirror reflection
    case forest            // forest, woods, trail
    case snow
    case sunset            // sunset / sunrise / golden hour sky
    case sky               // sky and clouds dominate
    case flower            // flowers, plants close up
    case pet
    case indoor
    case document          // text, screens, paper
    case general           // nothing confident

    /// Landscape family, used for the landscape-specific framer and style.
    public var isLandscape: Bool {
        switch self {
        case .mountain, .coast, .lakeReflection, .forest, .snow, .sunset, .sky: return true
        default: return false
        }
    }

    public var involvesPeople: Bool { self == .portrait || self == .group }

    /// Label shown in the viewfinder chip (matches Luma 0.12 wording where it existed).
    public var displayName: String {
        switch self {
        case .portrait: return "人像"
        case .group: return "合影"
        case .food: return "美食"
        case .architecture: return "建筑"
        case .street: return "街拍"
        case .nightCity: return "夜景"
        case .mountain: return "风光 · 山景"
        case .coast: return "风光 · 海岸"
        case .lakeReflection: return "风光 · 倒影"
        case .forest: return "风光 · 森林"
        case .snow: return "风光 · 雪景"
        case .sunset: return "风光 · 晚霞"
        case .sky: return "风光 · 天空为主"
        case .flower: return "花草"
        case .pet: return "宠物"
        case .indoor: return "室内"
        case .document: return "文档"
        case .general: return "取景"
        }
    }

    /// Default composition tip for the scene (strings reused from Luma 0.12).
    public var compositionTip: String {
        switch self {
        case .portrait: return "留一点环境，交代故事发生的地方"
        case .group: return "保持队形，大家一起看镜头"
        case .food: return "从斜上方拍，保留食物的层次"
        case .architecture: return "对齐建筑的竖边，留些天空"
        case .street: return "用街道的线条把视线引向主体"
        case .nightCity: return "双手夹紧手机，等画面稳定再拍"
        case .mountain: return "给山峰上方留些空间"
        case .coast: return "让岸线从角落延伸入画"
        case .lakeReflection: return "有倒影时把水线放在中央"
        case .forest: return "让林间小径从角落延伸"
        case .snow: return "保留雪面纹理，避开反光"
        case .sunset: return "用远处轮廓衬托晚霞"
        case .sky: return "让地平线靠近上方或下方的三分线"
        case .flower: return "试着降低机位，带一点前景"
        case .pet: return "降低机位，与它的视线齐平"
        case .indoor: return "让光从侧面照进来，避开手机的影子"
        case .document: return "镜头与纸面平行，避开反光"
        case .general: return "轻点画面选择对焦位置"
        }
    }
}

/// Maps Apple `VNClassifyImageRequest` identifiers to scene evidence.
///
/// Luma 0.12 joined the top-12 labels into one string and called
/// `String.contains("sky")`, so "skyscraper" voted for landscape, "houseplant"
/// for scenery, "watercraft" for water, and the first keyword list checked won
/// regardless of confidence. This table matches whole identifiers first, then
/// whole underscore-separated tokens, and every match carries a weight.
public struct VisionLabelMap: Sendable {
    public struct Vote: Sendable, Equatable {
        public let scene: SceneKind
        public let weight: Double
        public init(_ scene: SceneKind, _ weight: Double) { self.scene = scene; self.weight = weight }
    }

    /// Whole-identifier rules. Checked before tokens, so they override them.
    public var identifiers: [String: [Vote]]
    /// Single-token rules (identifier split on "_" / space / "-").
    public var tokens: [String: [Vote]]
    /// Identifiers that must never vote (generic or misleading).
    public var ignored: Set<String>

    public init(identifiers: [String: [Vote]], tokens: [String: [Vote]], ignored: Set<String>) {
        self.identifiers = identifiers; self.tokens = tokens; self.ignored = ignored
    }

    public func votes(for identifier: String) -> [Vote] {
        let id = identifier.lowercased()
        if ignored.contains(id) { return [] }
        if let v = identifiers[id] { return v }
        var out: [Vote] = []
        var seen = Set<SceneKind>()
        for t in Self.tokenize(id) {
            for v in tokens[t] ?? [] where !seen.contains(v.scene) {
                out.append(v); seen.insert(v.scene)
            }
        }
        return out
    }

    static func tokenize(_ s: String) -> [String] {
        s.split(whereSeparator: { $0 == "_" || $0 == " " || $0 == "-" || $0 == "/" }).map(String.init)
    }

    /// Default mapping. Identifiers follow Apple's taxonomy style
    /// (`lowercase_with_underscores`). Unknown identifiers simply do not vote.
    public static let standard: VisionLabelMap = {
        typealias V = Vote
        let tokens: [String: [V]] = [
            // people
            "people": [V(.portrait, 0.4), V(.group, 0.4)], "person": [V(.portrait, 0.6)],
            "portrait": [V(.portrait, 1.0)], "selfie": [V(.portrait, 1.0)],
            "crowd": [V(.street, 0.6), V(.group, 0.3)], "wedding": [V(.group, 0.6)],
            // food
            "food": [V(.food, 1.0)], "dish": [V(.food, 0.9)], "meal": [V(.food, 1.0)],
            "dessert": [V(.food, 1.0)], "cake": [V(.food, 1.0)], "fruit": [V(.food, 0.6), V(.flower, 0.1)],
            "coffee": [V(.food, 0.8)], "drink": [V(.food, 0.7)], "beverage": [V(.food, 0.7)],
            "breakfast": [V(.food, 1.0)], "lunch": [V(.food, 1.0)], "dinner": [V(.food, 1.0)],
            "noodles": [V(.food, 1.0)], "pizza": [V(.food, 1.0)], "sushi": [V(.food, 1.0)],
            "bread": [V(.food, 0.9)], "salad": [V(.food, 1.0)], "soup": [V(.food, 1.0)],
            // architecture & city
            "building": [V(.architecture, 0.9)], "architecture": [V(.architecture, 1.0)],
            "skyscraper": [V(.architecture, 1.0)], "skyline": [V(.architecture, 0.8), V(.nightCity, 0.2)],
            "tower": [V(.architecture, 0.8)], "bridge": [V(.architecture, 0.6)],
            "church": [V(.architecture, 0.9)], "temple": [V(.architecture, 0.9)], "castle": [V(.architecture, 0.9)],
            "cityscape": [V(.architecture, 0.8)], "city": [V(.architecture, 0.5), V(.street, 0.4)],
            "street": [V(.street, 1.0)], "road": [V(.street, 0.7)], "alley": [V(.street, 1.0)],
            "crosswalk": [V(.street, 1.0)], "sidewalk": [V(.street, 0.9)], "storefront": [V(.street, 0.8)],
            "neon": [V(.nightCity, 1.0)], "night": [V(.nightCity, 0.7)], "nightlife": [V(.nightCity, 1.0)],
            "fireworks": [V(.nightCity, 0.8)],
            // landscape families
            "mountain": [V(.mountain, 1.0)], "mountains": [V(.mountain, 1.0)], "hill": [V(.mountain, 0.7)],
            "cliff": [V(.mountain, 0.7), V(.coast, 0.3)], "canyon": [V(.mountain, 0.9)],
            "valley": [V(.mountain, 0.8)], "ridge": [V(.mountain, 0.9)], "volcano": [V(.mountain, 1.0)],
            "glacier": [V(.snow, 0.6), V(.mountain, 0.4)], "iceberg": [V(.snow, 0.5), V(.coast, 0.3)],
            "beach": [V(.coast, 1.0)], "coast": [V(.coast, 1.0)], "coastline": [V(.coast, 1.0)],
            "seashore": [V(.coast, 1.0)], "ocean": [V(.coast, 1.0)], "sea": [V(.coast, 0.9)],
            "shore": [V(.coast, 0.9)], "wave": [V(.coast, 0.8)], "surf": [V(.coast, 0.7)],
            "lake": [V(.lakeReflection, 0.9)], "pond": [V(.lakeReflection, 0.8)],
            "reflection": [V(.lakeReflection, 1.0)], "river": [V(.lakeReflection, 0.5), V(.forest, 0.2)],
            "waterfall": [V(.forest, 0.6), V(.mountain, 0.3)],
            "forest": [V(.forest, 1.0)], "woods": [V(.forest, 1.0)], "woodland": [V(.forest, 1.0)],
            "jungle": [V(.forest, 1.0)], "trail": [V(.forest, 0.6)], "tree": [V(.forest, 0.4)],
            "snow": [V(.snow, 1.0)], "snowy": [V(.snow, 1.0)], "ski": [V(.snow, 0.8)], "ice": [V(.snow, 0.6)],
            "sunset": [V(.sunset, 1.0)], "sunrise": [V(.sunset, 1.0)], "dusk": [V(.sunset, 0.8)],
            "twilight": [V(.sunset, 0.6), V(.nightCity, 0.2)], "dawn": [V(.sunset, 0.8)],
            "sky": [V(.sky, 0.8)], "cloud": [V(.sky, 0.7)], "clouds": [V(.sky, 0.7)],
            "cloudy": [V(.sky, 0.6)], "rainbow": [V(.sky, 0.9)], "aurora": [V(.sky, 1.0)],
            "desert": [V(.mountain, 0.4), V(.sky, 0.3)], "grassland": [V(.mountain, 0.3), V(.sky, 0.3)],
            "meadow": [V(.flower, 0.3), V(.mountain, 0.3)], "field": [V(.sky, 0.2)],
            "landscape": [V(.mountain, 0.3), V(.sky, 0.3)], "nature": [V(.forest, 0.15), V(.mountain, 0.15)],
            // flowers & plants
            "flower": [V(.flower, 1.0)], "flowers": [V(.flower, 1.0)], "blossom": [V(.flower, 1.0)],
            "bouquet": [V(.flower, 0.9)], "rose": [V(.flower, 0.9)], "tulip": [V(.flower, 1.0)],
            "sunflower": [V(.flower, 1.0)], "plant": [V(.flower, 0.4)], "leaf": [V(.flower, 0.4)],
            // pets
            "dog": [V(.pet, 1.0)], "cat": [V(.pet, 1.0)], "puppy": [V(.pet, 1.0)], "kitten": [V(.pet, 1.0)],
            "pet": [V(.pet, 1.0)], "rabbit": [V(.pet, 0.8)], "hamster": [V(.pet, 0.9)],
            // indoor & documents
            "indoor": [V(.indoor, 0.8)], "room": [V(.indoor, 0.8)], "interior": [V(.indoor, 0.7), V(.architecture, 0.2)],
            "kitchen": [V(.indoor, 0.7)], "office": [V(.indoor, 0.7)], "bedroom": [V(.indoor, 0.9)],
            "restaurant": [V(.indoor, 0.4), V(.food, 0.3)], "cafe": [V(.indoor, 0.4), V(.food, 0.3)],
            "document": [V(.document, 1.0)], "text": [V(.document, 0.7)], "paper": [V(.document, 0.6)],
            "screenshot": [V(.document, 0.9)], "receipt": [V(.document, 1.0)], "book": [V(.document, 0.5)],
        ]
        // Whole identifiers that would otherwise be mis-tokenized.
        let identifiers: [String: [V]] = [
            "houseplant": [V(.indoor, 0.6), V(.flower, 0.3)],
            "power_plant": [V(.architecture, 0.6)],
            "water_body": [V(.lakeReflection, 0.5), V(.coast, 0.4)],
            "watercraft": [V(.coast, 0.3)],
            "boat": [V(.coast, 0.4), V(.lakeReflection, 0.2)],
            "sunset_sunrise": [V(.sunset, 1.0)],
            "night_sky": [V(.sky, 0.6), V(.nightCity, 0.3)],
            "car_seat": [], "seat": [], "seal": [V(.coast, 0.2)],
            "dishwasher": [V(.indoor, 0.6)], "streetcar": [V(.street, 0.6)],
            "christmas_tree": [V(.indoor, 0.5)], "flowerpot": [V(.flower, 0.4), V(.indoor, 0.3)],
            "sky_diving": [V(.sky, 0.3)], "skateboard": [V(.street, 0.4)],
            "stained_glass": [V(.architecture, 0.6)],
        ]
        // Generic labels that carry no scene information.
        let ignored: Set<String> = [
            "structure", "outdoor", "material", "textile", "clothing", "adult", "machine",
            "conveyance", "vehicle", "equipment", "liquid", "water", "wood_processed", "art",
        ]
        return VisionLabelMap(identifiers: identifiers, tokens: tokens, ignored: ignored)
    }()
}
